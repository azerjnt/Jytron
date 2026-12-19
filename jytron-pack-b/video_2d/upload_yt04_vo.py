import json, tarfile, urllib.request
from pathlib import Path

OUT = Path('/home/bridgeuser/video-2d/yt04_sans_vo')
ids = sorted(p.stem for p in OUT.glob('*.flac'))
print('CLIPS:', len(ids))
assert len(ids) == 102, f'expected 102 got {len(ids)}'
tp = Path('/home/bridgeuser/video-2d/yt04_sans_vo_flac.tar')
with tarfile.open(tp, 'w') as tf:
    for cid in ids:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
sz = tp.stat().st_size
req = urllib.request.Request("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnEG3zGSY_MHxHaJqfDEZqhNyAScQiMd2MI5u4cpAS76asfJXzPDaxsjjcBqx_-YQgkfFFgyiCHKHGIOkXPuD8WlGBAlSWkm9hreWb1mtbY&session_crd=AHSoBRXaX3K3duXlWUFe1-iT4gj8hs-ax6OifamV3Oqy4jx1n-thF3Wm5gRDQ7Dl3ByHD6GSlLoMmL3kF6Q&upload_protocol=resumable", data=tp.read_bytes(), method='PUT', headers={
    'X-Goog-Upload-Offset': '0',
    'X-Goog-Upload-Command': 'upload, finalize',
    'X-Goog-Upload-Total-Size': str(sz),
    'Content-Type': 'application/x-tar',
})
with urllib.request.urlopen(req, timeout=90) as r:
    print('UP_STATUS:', r.headers.get('X-Goog-Upload-Status'), sz)
    print(r.read().decode('utf-8', 'ignore')[:500])
