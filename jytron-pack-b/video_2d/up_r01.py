import os, urllib.request
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnEcgshoI8SsTHY8z77yD5YjwGOgfZcs7v39aAnS2RQ6m_aWwKy8om0jjKTdEksv5n091eEs37gpkYAYMrVOlFg8ZKzWfLY854ImjdC0Tg&session_crd=AHSoBRVjDXEgKNfciGlQV4X14H2fbma95xmGA1pj4pR1V17LWsNFbSoXEPv3lNVjjgwJAhlSZprMCOdXE7c&upload_protocol=resumable"
P = "/home/bridgeuser/video-2d/r01_vo_flac.tar"
total = os.path.getsize(P)
CHUNK = 4 * 1024 * 1024
off = 0
with open(P, 'rb') as f:
    while off < total:
        data = f.read(CHUNK)
        last = (off + len(data)) >= total
        cmd = 'upload, finalize' if last else 'upload'
        req = urllib.request.Request(URI, data=data, method='PUT', headers={
            'X-Goog-Upload-Offset': str(off),
            'X-Goog-Upload-Command': cmd,
            'X-Goog-Upload-Total-Size': str(total),
            'Content-Type': 'application/x-tar',
        })
        with urllib.request.urlopen(req, timeout=60) as r:
            st = r.headers.get('X-Goog-Upload-Status', '')
            body = r.read().decode('utf-8', 'ignore')
        off += len(data)
        print(f"UP {off}/{total} status={st} {body[:260] if last else ''}", flush=True)
