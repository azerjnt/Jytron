import secrets, subprocess
from pathlib import Path
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse

ROOT = (Path.home() / "jytron").resolve()
TOKEN_FILE = Path.home() / ".jy_token"
if not TOKEN_FILE.exists():
    TOKEN_FILE.write_text(secrets.token_urlsafe(32))
    TOKEN_FILE.chmod(0o600)
TOKEN = TOKEN_FILE.read_text().strip()

mcp = FastMCP(
    "jytron",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

def safe(p):
    full = (ROOT / p).resolve()
    if full != ROOT and ROOT not in full.parents:
        raise ValueError("yol ~/jytron disina cikamaz")
    return full

@mcp.tool()
def run(cmd: str, timeout: int = 60) -> str:
    """~/jytron klasorunde bir kabuk komutu calistirir (en fazla 300 sn)."""
    try:
        r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True,
                           text=True, timeout=min(timeout, 300))
    except subprocess.TimeoutExpired:
        return "zaman asimi"
    return f"[cikis {r.returncode}]\n" + (r.stdout + r.stderr)[-8000:]

@mcp.tool()
def read_file(path: str) -> str:
    """~/jytron icindeki bir dosyayi okur."""
    return safe(path).read_text(errors="replace")[:20000]

@mcp.tool()
def write_file(path: str, content: str) -> str:
    """~/jytron icinde bir dosya yazar veya uzerine yazar."""
    p = safe(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"{len(content)} karakter yazildi: {p}"

@mcp.tool()
def list_files(path: str = ".") -> str:
    """Bir klasordeki dosyalari listeler."""
    p = safe(path)
    return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir()))

class Auth:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if scope["path"].startswith("/.well-known"):
                return await PlainTextResponse("yok", status_code=404)(scope, receive, send)
            h = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            got = h.get("x-api-key", "")
            if h.get("authorization", "").startswith("Bearer "):
                got = h["authorization"][7:]
            if not secrets.compare_digest(got.encode(), TOKEN.encode()):
                return await PlainTextResponse("yetkisiz", status_code=401)(scope, receive, send)
        await self.app(scope, receive, send)

if __name__ == "__main__":
    print("Sunucu 127.0.0.1:8765 uzerinde")
    uvicorn.run(Auth(mcp.streamable_http_app()), host="127.0.0.1", port=8765)
