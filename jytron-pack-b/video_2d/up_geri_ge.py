import time, urllib.request
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnF7M_00mOXl0ETLiGubFhagoJ5uSZ3gmlH4cZrhpLkn6YXdt6cn6wzcruwFF2dbho5ygq5h63wnUnpDZpkm9VaSR76DvboBams_NVHqJO0&session_crd=AHSoBRVec0svyq0vlv5qSiLFhYHYEXCb2iHHVqGCZmOQiZ5TXV8VDNU3ddhCSFEXbp23bpmtjlSYPkDHBJY&upload_protocol=resumable"
P = '/home/bridgeuser/video-2d/yt04_geri_ge_vo.tar'
sz = __import__('os').path.getsize(P)
CHUNK = 2 * 1024 * 1024
off = 0
f = open(P, 'rb')
while off < sz:
    f.seek(off)
    data = f.read(CHUNK)
    end = off + len(data) >= sz
    last = None
    for att in range(5):
        try:
            req = urllib.request.Request(URI, data=data, method='PUT', headers={
                'X-Goog-Upload-Offset': str(off),
                'X-Goog-Upload-Command': 'upload, finalize' if end else 'upload',
                'X-Goog-Upload-Total-Size': str(sz),
                'Content-Type': 'application/x-tar',
            })
            with urllib.request.urlopen(req, timeout=300) as r:
                st = r.headers.get('X-Goog-Upload-Status')
                body = r.read().decode('utf-8', 'ignore')
                print(f'CHUNK off={off} len={len(data)} st={st}', flush=True)
                if end:
                    print('FINAL:', body[:400], flush=True)
            last = None
            break
        except Exception as e:
            last = str(e)[:120]
            print(f'RETRY off={off} att={att} err={last}', flush=True)
            time.sleep(3 * (att + 1))
    if last is not None:
        raise SystemExit(f'chunk failed at {off}: {last}')
    off += len(data)
print(f'UPLOAD_DONE bytes={sz}', flush=True)
