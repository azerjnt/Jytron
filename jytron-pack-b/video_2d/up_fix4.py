import os, urllib.request
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnEy4N59f9DMzMlodrwPbjkAAlH67ET4xBxkw-1tMqUBe_QlJVjVxIy_mNo-wNq9UBKAxKU2v6hPh7M9P1AIJNRn5QZYGp_3yNht9xWM9A&session_crd=AHSoBRUfx1XcVFymcCzbfjoA6Q4dvzwNAxcWIT1oJS6hVWktsT0PKnWjJwJRxcMuWR811E5yvNNT3YPuexQ&upload_protocol=resumable"
P = "/home/bridgeuser/video-2d/r01_fix4.tar"
data = open(P, 'rb').read()
req = urllib.request.Request(URI, data=data, method='PUT', headers={
    'X-Goog-Upload-Offset': '0',
    'X-Goog-Upload-Command': 'upload, finalize',
    'X-Goog-Upload-Total-Size': str(len(data)),
    'Content-Type': 'application/x-tar',
})
with urllib.request.urlopen(req, timeout=60) as r:
    print(r.headers.get('X-Goog-Upload-Status'), r.read().decode('utf-8', 'ignore')[:260])
