import json, os, stat, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path

ROOT = Path("/home/bridgeuser/video-2d")
TOOLS = ROOT / "tools"
FONTS = TOOLS / "fonts"
for d in [ROOT, TOOLS, FONTS, ROOT/"audio", ROOT/"sfx", ROOT/"engine", ROOT/"project", ROOT/"out", ROOT/"out/stills", ROOT/"out/frames"]:
    d.mkdir(parents=True, exist_ok=True)

def say(msg):
    print(msg, flush=True)

def fetch(url, dest):
    say(f"fetching {url} -> {dest}")
    subprocess.run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(dest), url], check=True, timeout=300)

def unzip_preserve(zip_path, dest_dir):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (dest_dir / info.filename).resolve()
            if not str(target).startswith(str(dest_dir.resolve())):
                raise RuntimeError(f"zip slip: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # handle symlinks inside unix zips
            mode = (info.external_attr >> 16) & 0o177777
            if stat.S_ISLNK(mode):
                link_to = zf.read(info.filename).decode("utf-8")
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(link_to, target)
            else:
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                if mode:
                    os.chmod(target, mode & 0o777)

paths = {}

# 1. ffmpeg via imageio-ffmpeg aarch64 wheel (exact setup.py method)
ff_dir = TOOLS / "ffmpeg"
ff_bin = ff_dir / "ffmpeg"
if not ff_bin.exists():
    say("=== Installing ffmpeg (imageio-ffmpeg manylinux_2_28_aarch64) ===")
    with urllib.request.urlopen("https://pypi.org/pypi/imageio-ffmpeg/json", timeout=30) as r:
        meta = json.load(r)
    wheel_url = None
    wheel_name = None
    for u in meta["urls"]:
        if "aarch64" in u["filename"] and u["filename"].endswith(".whl"):
            wheel_url, wheel_name = u["url"], u["filename"]
            break
    if not wheel_url:
        # scan releases newest-first
        for ver in reversed(list(meta["releases"].keys())):
            for u in meta["releases"][ver]:
                if "aarch64" in u["filename"] and u["filename"].endswith(".whl"):
                    wheel_url, wheel_name = u["url"], u["filename"]
                    break
            if wheel_url:
                break
    say(f"selected wheel: {wheel_name}")
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / wheel_name
        fetch(wheel_url, wp)
        ex = Path(td) / "ex"
        unzip_preserve(wp, ex)
        bins = list((ex / "imageio_ffmpeg" / "binaries").glob("ffmpeg-*"))
        ff_dir.mkdir(parents=True, exist_ok=True)
        ff_bin.write_bytes(bins[0].read_bytes())
        os.chmod(ff_bin, 0o755)
else:
    say("ffmpeg already present")
r = subprocess.run([str(ff_bin), "-version"], capture_output=True, text=True, timeout=15)
say("ffmpeg ver: " + (r.stdout.splitlines()[0] if r.stdout else r.stderr[:200]))
paths["ffmpeg"] = str(ff_bin)

# 2. chrome-headless-shell linux-arm64 (exact setup.py method, fallback to CfT latest)
ch_root = TOOLS / "chrome"
ch_bin = None
for p in ch_root.rglob("chrome-headless-shell"):
    if p.is_file() and os.access(p, os.X_OK):
        ch_bin = p
        break
if not ch_bin:
    say("=== Installing chrome-headless-shell (linux-arm64) ===")
    cft_url = None
    # try skill's pinned version first
    pinned = "https://storage.googleapis.com/chrome-for-testing-public/158.0.8127.91/linux-arm64/chrome-headless-shell-linux-arm64.zip"
    try:
        req = urllib.request.Request(pinned, method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as r:
            if r.status == 200:
                cft_url = pinned
    except Exception as e:
        say(f"pinned CfT not available ({e}), checking last-known-good...")
    if not cft_url:
        try:
            with urllib.request.urlopen("https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json", timeout=20) as r:
                cft = json.load(r)
            for item in cft["channels"]["Stable"]["downloads"].get("chrome-headless-shell", []):
                if item["platform"] == "linux-arm64":
                    cft_url = item["url"]
                    break
            say(f"CfT Stable linux-arm64: {cft_url}")
        except Exception as e:
            say(f"CfT lookup err: {e}")
    if cft_url:
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "chs.zip"
            fetch(cft_url, zp)
            unzip_preserve(zp, ch_root)
        for p in ch_root.rglob("chrome-headless-shell"):
            if p.is_file():
                os.chmod(p, 0o755)
                ch_bin = p
                break
if ch_bin:
    say(f"chrome-headless-shell: {ch_bin}")
    r = subprocess.run([str(ch_bin), "--no-sandbox", "--version"], capture_output=True, text=True, timeout=15)
    say("chrome ver: " + (r.stdout.strip() or r.stderr.strip()[:200]))
    paths["chrome"] = str(ch_bin)
else:
    say("WARNING: chrome-headless-shell linux-arm64 not found!")

# 3. Rounded bold Turkish-capable font (Nunito Black + ExtraBold + Bold from Google Fonts GitHub)
font_urls = {
    "Nunito-Black.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nunito/Nunito%5Bwght%5D.ttf",
    "Fredoka-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/fredoka/Fredoka%5Bwdth%2Cwght%5D.ttf",
}
# Prefer static TTFs via google fonts API or fontsource jsdelivr for 100% deterministic weight 900 in canvas!
static_urls = {
    "Nunito-Bold.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-ext-700-normal.ttf",
    "Nunito-ExtraBold.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-ext-800-normal.ttf",
    "Nunito-Black.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-ext-900-normal.ttf",
    "Nunito-Black-latin.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-900-normal.ttf",
    "Nunito-Bold-latin.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-700-normal.ttf",
    "Nunito-ExtraBold-latin.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-800-normal.ttf",
    "Nunito-SemiBold-latin.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-600-normal.ttf",
    "Nunito-SemiBold.ttf": "https://cdn.jsdelivr.net/fontsource/fonts/nunito@latest/latin-ext-600-normal.ttf",
}
for fname, url in static_urls.items():
    dest = FONTS / fname
    if not dest.exists():
        try:
            fetch(url, dest)
        except Exception as e:
            say(f"font skip {fname}: {e}")
# Also grab variable Nunito TTF as full-charset fallback (contains both latin + latin-ext in one file!)
var_nunito = FONTS / "Nunito-Var.ttf"
if not var_nunito.exists():
    try:
        fetch("https://raw.githubusercontent.com/google/fonts/main/ofl/nunito/Nunito%5Bwght%5D.ttf", var_nunito)
    except Exception as e:
        say(f"var nunito skip: {e}")

# Also grab static Nunito from github/googlefonts/nunito if available
paths["fonts_dir"] = str(FONTS)
paths["python"] = sys.executable
(TOOLS / "paths.json").write_text(json.dumps(paths, indent=2))
say("FONTS: " + str(sorted(p.name for p in FONTS.iterdir())))
say("=== SETUP DONE ===")
