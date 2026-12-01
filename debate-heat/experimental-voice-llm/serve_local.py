"""Local server for the Debate Heat site, with on-demand retrieval of one public video.

    python tools/serve_local.py            # serves ./site on http://127.0.0.1:8765

It serves the static site, plus two services used by the Analyze and Demo pages:

    POST /api/score      body = {"texts": [...], "lang": "en" | "fr"}

scores the tone and the emotion of passages of text with pre-trained models on this computer
(emotion_audit/models_local.py). Speech-to-text stays in the browser. The models need the optional
packages of tools/requirements-models.txt; without them the page keeps the team lexicon.

    GET /api/fetch?url=<page on videos.assemblee-nationale.fr>&start=<s>&dur=<s>

which downloads an excerpt of that single video with yt-dlp (ffmpeg needed) and returns it
to the page, where it is transcribed and analysed in the browser. Scope, on purpose:
one video per request, only when a user asks, only hosts of the Assemblée nationale,
one download at a time, nothing kept beyond the last excerpt. Never used for the leaderboard.

Requirements: pip install yt-dlp ; ffmpeg on the PATH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emotion_audit import models_local  # noqa: E402  (light import: the models load on first use)

PAGE_HOSTS = ("assemblee-nationale.fr",)                 # what a user may paste
MEDIA_HOSTS = ("assemblee-nationale.fr", "vodalys.com")  # where the stream may live
MAX_DUR = 15 * 60          # seconds; only 720p exists (~11 MB a minute) and the browser decodes it all in memory
TIMEOUT = 15 * 60
UA = "Mozilla/5.0 (debate-heat local helper)"
LOCK = threading.Lock()
CACHE = Path(tempfile.gettempdir()) / "debate_heat_media"


def host_ok(url: str, hosts: tuple[str, ...]) -> bool:
    try:
        p = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    h = (p.hostname or "").lower()
    return p.scheme == "https" and any(h == d or h.endswith("." + d) for d in hosts)


def ytdlp_cmd() -> list[str]:
    # ER_YTDLP lets a test replace the downloader.
    return shlex.split(os.environ["ER_YTDLP"]) if os.environ.get("ER_YTDLP") else [sys.executable, "-m", "yt_dlp"]


def tools_status() -> dict:
    try:
        ok = subprocess.run(ytdlp_cmd() + ["--version"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    miss = models_local.missing()
    return {"ok": True, "ytdlp": ok, "ffmpeg": shutil.which("ffmpeg") is not None, "max_dur": MAX_DUR,
            "models": not miss, "models_missing": miss, "models_list": models_local.MODELS, "device": models_local.device(),
            "models_ready": STATE["ready"]}


MAX_BODY = 1 << 20
MAX_TEXTS = 64
MODEL_LOCK = threading.Lock()      # one scoring at a time: the models are not shared between threads
STATE = {"ready": False}


def warm_up() -> None:
    with MODEL_LOCK:
        models_local.warm_up()
    STATE["ready"] = True


def http_get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:  # noqa: S310 (https only, host checked by caller)
        return r.read(2_000_000).decode("utf-8", "replace")


def stream_candidates(page_url: str) -> list[str]:
    """Fallback when yt-dlp does not recognise the page: look for a stream address in the page
    and in the player's description files. Best effort; the site layout may change."""
    out: list[str] = []
    texts: list[str] = []
    try:
        texts.append(http_get(page_url))
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"/video\.(\d+_[0-9a-f]+)", page_url)
    if m:
        base = f"https://videos.assemblee-nationale.fr/Datas/an/portail/video/{m.group(1)}/content/"
        for name in ("data.nvs", "finalplayer.nvs"):
            try:
                texts.append(http_get(base + name))
            except Exception:  # noqa: BLE001
                pass
    for t in texts:
        for u in re.findall(r"https?:[\\/]+[^\s\"'<>]+?\.(?:m3u8|mp4)[^\s\"'<>]*", t):
            u = u.replace("\\/", "/").replace("&amp;", "&")
            if u.startswith("http:"):
                u = "https:" + u[5:]
            if host_ok(u, MEDIA_HOSTS) and u not in out:
                out.append(u)
    return out


def download(url: str, start: int, dur: int, dest: Path) -> str:
    """Run yt-dlp for one excerpt. Returns "" on success, else the last error line."""
    tmpl = str(dest.with_suffix("")) + ".%(ext)s"
    cmd = ytdlp_cmd() + [
        "--no-playlist", "--no-progress", "--no-warnings", "--user-agent", UA,
        "-S", "res:480", "--remux-video", "mp4",
        "--download-sections", f"*{start}-{start + dur}",
        "-o", tmpl, url,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return "download took too long and was stopped"
    except OSError as e:
        return f"yt-dlp not found ({e})"
    if r.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
        return ""
    lines = [x for x in (r.stderr or r.stdout or "").strip().splitlines() if x.strip()]
    return lines[-1][:300] if lines else "failed without a message"


def fetch_excerpt(url: str, start: int, dur: int) -> tuple[Path | None, str]:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{url}|{start}|{dur}".encode()).hexdigest()[:16]
    dest = CACHE / f"{key}.mp4"
    if dest.exists() and dest.stat().st_size > 0:
        return dest, ""
    for old in CACHE.iterdir():            # keep nothing but the excerpt being asked
        old.unlink(missing_ok=True)
    err = download(url, start, dur, dest)
    if not err:
        return dest, ""
    for cand in stream_candidates(url):
        if not download(cand, start, dur, dest):
            return dest, ""
    return None, err


class Handler(SimpleHTTPRequestHandler):
    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _local(self) -> bool:
        # Refuse requests driven by another website (DNS rebinding, cross-site calls).
        host = (self.headers.get("Host") or "").split(":")[0]
        origin = self.headers.get("Origin")
        if host not in ("127.0.0.1", "localhost"):
            return False
        return origin is None or urllib.parse.urlsplit(origin).hostname in ("127.0.0.1", "localhost")

    def do_POST(self) -> None:  # noqa: N802
        p = urllib.parse.urlsplit(self.path)
        if not self._local():
            return self._json(403, {"error": "Local access only."})
        if p.path != "/api/score":
            return self._json(404, {"error": "Unknown address."})
        miss = models_local.missing()
        if miss:
            return self._json(503, {"error": "Missing packages: " + ", ".join(miss) + " (pip install -r tools/requirements-models.txt)."})
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BODY:
            return self._json(400, {"error": "Empty or too large request."})
        try:
            req = json.loads(self.rfile.read(size).decode("utf-8"))
            texts = [str(t)[:2000] for t in req["texts"]]
            lang = "fr" if req.get("lang") == "fr" else "en"
        except (ValueError, KeyError, TypeError):
            return self._json(400, {"error": "Expected {\"texts\": [...], \"lang\": \"en\" or \"fr\"}."})
        if len(texts) > MAX_TEXTS:
            return self._json(400, {"error": f"At most {MAX_TEXTS} passages a request."})
        try:
            with MODEL_LOCK:
                scores = models_local.score(texts, lang)
        except Exception as e:  # noqa: BLE001  (reported to the page, which falls back to the lexicon)
            import traceback
            traceback.print_exc()
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        STATE["ready"] = True
        return self._json(200, {"scores": scores})

    def do_GET(self) -> None:  # noqa: N802
        p = urllib.parse.urlsplit(self.path)
        if not p.path.startswith("/api/"):
            return super().do_GET()
        if not self._local():
            return self._json(403, {"error": "Local access only."})
        if p.path == "/api/ping":
            return self._json(200, tools_status())
        if p.path != "/api/fetch":
            return self._json(404, {"error": "Unknown address."})
        q = urllib.parse.parse_qs(p.query)
        url = (q.get("url") or [""])[0].strip()
        try:
            start = max(0, int(float((q.get("start") or ["0"])[0])))
            dur = int(float((q.get("dur") or ["600"])[0]))
        except ValueError:
            return self._json(400, {"error": "Invalid start or duration."})
        if not host_ok(url, PAGE_HOSTS):
            return self._json(400, {"error": "Only https links to the Assemblée nationale video site are accepted."})
        if not 5 <= dur <= MAX_DUR:
            return self._json(400, {"error": f"The excerpt must last between 5 seconds and {MAX_DUR // 60} minutes."})
        st = tools_status()
        if not st["ytdlp"] or not st["ffmpeg"]:
            missing = " and ".join(n for n, k in (("yt-dlp (pip install yt-dlp)", "ytdlp"), ("ffmpeg", "ffmpeg")) if not st[k])
            return self._json(503, {"error": f"Missing on this computer: {missing}."})
        if not LOCK.acquire(blocking=False):
            return self._json(429, {"error": "A video is already being retrieved. One at a time."})
        try:
            path, err = fetch_excerpt(url, start, dur)
        finally:
            LOCK.release()
        if path is None:
            return self._json(502, {"error": f"The video could not be retrieved: {err}"})
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def log_message(self, fmt: str, *args) -> None:  # quieter console
        if "/api/" in str(args[0] if args else ""):   # args[0] is an HTTPStatus for send_error
            super().log_message(fmt, *args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="site", help="built site directory (default: site)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    if not (root / "index.html").exists():
        sys.exit(f"{root} does not look like the built site (index.html missing). Build it first.")
    st = tools_status()
    print(f"Debate Heat: http://127.0.0.1:{a.port}/index.html")
    print(f"Video by link: yt-dlp {'ok' if st['ytdlp'] else 'MISSING (pip install yt-dlp)'}, "
          f"ffmpeg {'ok' if st['ffmpeg'] else 'MISSING'}")
    miss = models_local.missing()
    if miss:
        print("Tone and emotion: team lexicon only (optional packages missing: " + ", ".join(miss)
              + "; pip install -r tools/requirements-models.txt)")
    else:
        print(f"Tone and emotion: pre-trained text models on {models_local.device()}, loading in the background "
              "(first run downloads about 2.5 GB)")
        threading.Thread(target=warm_up, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, directory=str(root)))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
