import os, urllib.request
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnHwj00FwAkMqaFjbwYUCq859vwic_sik6Uk2uctk1yXXsfwLbDg4pJMlc1IrZgUkMMjPkIzgjS9tQ2P_BXeVibfRd04gq1jHZE4oZBXgg&session_crd=AHSoBRWJ8EuSkbAFQNQ7PdA97-BkUNH8Yx-JhJpFHHgDqQmPTpxy5TJb6uR9zqOD4s-aZ9q-S8riosJN6dc&upload_protocol=resumable"
P = '/home/bridgeuser/video-2d/yt03_lustig_vo.tar'
sz = os.path.getsize(P); CHUNK = 4 * 1024 * 1024; off = 0
with open(P, 'rb') as f:
    while off < sz:
        data = f.read(CHUNK); end = off + len(data) >= sz
        req = urllib.request.Request(URI, data=data, method='PUT', headers={
            'X-Goog-Upload-Offset': str(off), 'X-Goog-Upload-Command': 'upload, finalize' if end else 'upload',
            'X-Goog-Upload-Total-Size': str(sz), 'Content-Type': 'application/x-tar',
        })
        with urllib.request.urlopen(req, timeout=90) as r:
            body = r.read().decode('utf-8', 'ignore')
            print(f'chunk off={off} len={len(data)} st={r.headers.get("X-Goog-Upload-Status")}')
            if end: print(body[:400])
        off += len(data)
