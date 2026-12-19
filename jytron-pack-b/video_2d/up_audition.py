import urllib.request, os, json
from pathlib import Path

URI = 'https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnHochQc0LHrzSS3C1UUFZdzMa8au7c5pnEU3MIQC6JLWShjTWVIxinxT7lJr4BphHkZt7BIj8lN9oXssNkq2NAi0g3kexi0vOyPnIHqbg&session_crd=AHSoBRXLiTj8rfhmO6jmYiNKNwhPxC4QGZvVJzT9AI-rOxIVAVwrkR1cQZKzUf5i8Z3edspm9H_j3F8fGk8&upload_protocol=resumable'
P = Path('/home/bridgeuser/video-2d/audition_tr_bundle.tar')
data = P.read_bytes()
total = len(data)
chunk = 2 * 1024 * 1024
off = 0
while off < total:
    part = data[off:off+chunk]
    last = (off + len(part) >= total)
    cmd = 'upload, finalize' if last else 'upload'
    req = urllib.request.Request(URI, data=part, method='PUT', headers={
        'X-Goog-Upload-Offset': str(off),
        'X-Goog-Upload-Command': cmd,
        'X-Goog-Upload-Total-Size': str(total),
        'Content-Length': str(len(part)),
    })
    with urllib.request.urlopen(req, timeout=60) as r:
        st = r.headers.get('X-Goog-Upload-Status')
        body = r.read().decode('utf-8', 'ignore')
    off += len(part)
    print(f'CHUNK {off}/{total} status={st}', flush=True)
print('FINAL_BODY:', body[:400])
