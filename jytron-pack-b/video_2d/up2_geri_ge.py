import time, urllib.request, os
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnF7M_00mOXl0ETLiGubFhagoJ5uSZ3gmlH4cZrhpLkn6YXdt6cn6wzcruwFF2dbho5ygq5h63wnUnpDZpkm9VaSR76DvboBams_NVHqJO0&session_crd=AHSoBRVec0svyq0vlv5qSiLFhYHYEXCb2iHHVqGCZmOQiZ5TXV8VDNU3ddhCSFEXbp23bpmtjlSYPkDHBJY&upload_protocol=resumable"
P = '/home/bridgeuser/video-2d/yt04_geri_ge_vo.tar'
sz = os.path.getsize(P)
BUDGET = 80.0
t_start = time.time()

def query_off():
    try:
        req = urllib.request.Request(URI, data=b'', method='PUT', headers={
            'X-Goog-Upload-Command': 'query',
            'Content-Length': '0',
        })
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get('X-Goog-Upload-Size-Received', '0'))
    except Exception as e:
        print('QUERY_FAIL', str(e)[:100], flush=True)
        return None

off = query_off()
if off is None:
    print('CANNOT_RESUME', flush=True)
    raise SystemExit(2)
print(f'RESUME off={off} total={sz}', flush=True)
if off >= sz:
    print('ALREADY_DONE', flush=True)
    raise SystemExit(0)

CHUNK = 2 * 1024 * 1024
with open(P, 'rb') as f:
    while off < sz:
        if time.time() - t_start > BUDGET:
            print(f'BUDGET_STOP off={off}', flush=True)
            raise SystemExit(0)
        f.seek(off)
        data = f.read(CHUNK)
        end = off + len(data) >= sz
        last = None
        for att in range(3):
            try:
                req = urllib.request.Request(URI, data=data, method='PUT', headers={
                    'X-Goog-Upload-Offset': str(off),
                    'X-Goog-Upload-Command': 'upload, finalize' if end else 'upload',
                    'X-Goog-Upload-Total-Size': str(sz),
                    'Content-Type': 'application/x-tar',
                })
                with urllib.request.urlopen(req, timeout=55) as r:
                    st = r.headers.get('X-Goog-Upload-Status')
                    body = r.read().decode('utf-8', 'ignore')
                    print(f'CHUNK off={off} len={len(data)} st={st}', flush=True)
                    if end:
                        print('FINAL:', body[:400], flush=True)
                last = None
                break
            except Exception as e:
                last = str(e)[:110]
                print(f'RETRY off={off} att={att} err={last}', flush=True)
                time.sleep(2)
        if last is not None:
            print(f'CHUNK_FAIL off={off} err={last}', flush=True)
            raise SystemExit(3)
        off += len(data)
print(f'UPLOAD_DONE bytes={sz}', flush=True)
