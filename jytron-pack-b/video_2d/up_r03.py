import os, urllib.request
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnF4GEkVy-4EWqrgaQMWEc_GRtrhIrRRsjyxMtP1xw0UKBW3Fij1cCLZZzu3gkf1rdpgRsmTbBQwZZ_Omh039hHOmiMeZ4_sJppq-C798g&session_crd=AHSoBRXCVADW7u5anl7l70-Jq9YsWE8jlvAmuYlVUHFYNo5x8PitaI2gK0HdfuaxcMAeZrOyKpPiqXhdBGU&upload_protocol=resumable"
P = '/home/bridgeuser/video-2d/r03_vo_flac.tar'
sz = os.path.getsize(P)
CHUNK = 4 * 1024 * 1024
off = 0
with open(P, 'rb') as f:
    while off < sz:
        data = f.read(CHUNK)
        end = off + len(data) >= sz
        cmd = 'upload, finalize' if end else 'upload'
        req = urllib.request.Request(URI, data=data, method='PUT', headers={
            'X-Goog-Upload-Offset': str(off),
            'X-Goog-Upload-Command': cmd,
            'X-Goog-Upload-Total-Size': str(sz),
            'Content-Type': 'application/x-tar',
        })
        with urllib.request.urlopen(req, timeout=90) as r:
            st = r.headers.get('X-Goog-Upload-Status')
            body = r.read().decode('utf-8', 'ignore')
            print(f'chunk off={off} len={len(data)} status={st}')
            if end:
                print(body[:400])
        off += len(data)
