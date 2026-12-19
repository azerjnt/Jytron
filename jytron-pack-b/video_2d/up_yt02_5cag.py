import json, os, urllib.request
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnEN5fIQRWpBV9zwebLvG0ONSUm73r_ej2kjAAuU3VaEgPafHUD35SUS9wn4_F_qrizDmGL78fWZtRCTvsE4ESE9XrzZEtR43_DcfV4F0A&session_crd=AHSoBRWVdDJeq0ckS9-ukc6SWeWjDQpLoi2ISk_rd_NZ_rXyRlJ3TQQOeWHKesr-hjgpCfDq6pEnk0fEVCY&upload_protocol=resumable"
P = "/home/bridgeuser/video-2d/yt02_5cag_vo_flac.tar"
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
        print(f"UP {off}/{total} status={st} {body[:220] if last else ''}", flush=True)
