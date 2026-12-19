import shutil
from pathlib import Path
targets = [
    '/home/bridgeuser/jytron/video_2d/synth_yt02.py',
    '/home/bridgeuser/jytron/video_2d/up_yt02.py',
    '/home/bridgeuser/jytron/video_2d/yt02_lines.json',
    '/home/bridgeuser/jytron/video_2d/synth_yt02_ds.py',
    '/home/bridgeuser/jytron/video_2d/up_yt02_ds.py',
    '/home/bridgeuser/jytron/video_2d/up_yt02_ds_r6.py',
    '/home/bridgeuser/jytron/video_2d/retry6_yt02_ds.py',
    '/home/bridgeuser/jytron/video_2d/yt02_ds_lines.json',
    '/home/bridgeuser/video-2d/yt02_vo',
    '/home/bridgeuser/video-2d/yt02_vo_flac.tar',
    '/home/bridgeuser/video-2d/yt02_ds_vo',
    '/home/bridgeuser/video-2d/yt02_ds_vo_flac.tar',
    '/home/bridgeuser/video-2d/yt02_ds_retry6.tar',
]
for t in targets:
    p = Path(t)
    if p.is_dir():
        shutil.rmtree(p); print('RMDIR', t)
    elif p.exists():
        p.unlink(); print('RM', t)
    else:
        print('MISS', t)
print('CLEAN_DONE')
