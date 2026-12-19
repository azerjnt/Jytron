import os, subprocess
for p in ["video_2d/_probe.py","video_2d/_check_fonts.py","/home/bridgeuser/video-2d/engine/_bench_chrome.mjs","/home/bridgeuser/video-2d/out/bench_cdp.jpg","/home/bridgeuser/video-2d/out/bench_png.png","/home/bridgeuser/video-2d/out/bench_cjpg.jpg"]:
    if os.path.exists(p): os.remove(p); print("rm", p)
print("git:", subprocess.check_output(["git","status","-s"]).decode().strip())
print("v2d_dirs:", sorted(os.listdir("/home/bridgeuser/video-2d")))
print("sfx_count:", len(os.listdir("/home/bridgeuser/video-2d/sfx/wav")))
