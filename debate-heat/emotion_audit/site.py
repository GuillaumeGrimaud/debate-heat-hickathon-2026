# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Build the static multi-page site (GitHub Pages ready) of the debate platform.

  python -m emotion_audit.site --platform-model model.json --platform-reference reference.json --out site

The moderator and citizen views score subtitles in the browser with a lexicon-v1 model (lexicon_v1.py)
placed against parliamentary reference distributions (reference.py); both files are copied to site/model/.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

WEB = Path(__file__).with_name("web")
SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{title}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700;800&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<link rel="stylesheet" href="style.css">
<script src="common.js"></script>
</head>
<body>
<header id="top"></header>
<main class="wrap">
{body}
<footer class="site"><span>Hi!ckathon 2026 · Task 2 · Debate Heat: a reading aid for debates, not a judge of the speakers.</span>
<span>Everything runs in your browser; no video, sound or text is uploaded. The measure is the team's own model; only speech-to-text uses a pre-trained model (Whisper), under the organisers' exemption for the innovation task.</span></footer>
</main>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform-model", type=Path, required=True, help="lexicon-v1 JSON scored in the browser")
    ap.add_argument("--platform-reference", type=Path, required=True, help="reference distributions for that model")
    ap.add_argument("--out", type=Path, default=Path("site"))
    a = ap.parse_args()
    if a.out.exists():
        for old in a.out.glob("*.html"):   # pages removed from web/pages must not linger in the build
            old.unlink()
    for d in ("data", "model"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    for f in (a.platform_model, a.platform_reference):   # rebuilding from the copies already in site/model is fine
        dst = a.out / "model" / f.name
        if not dst.exists() or dst.resolve() != f.resolve():
            shutil.copy(f, dst)
    label = json.loads(a.platform_model.read_text()).get("label", a.platform_model.stem)
    index = {"platform": {"model": f"model/{a.platform_model.name}", "reference": f"model/{a.platform_reference.name}", "label": label}}
    (a.out / "data" / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    for f in ("style.css", "common.js", "engine.js", "debate.js", "asr.js", "asr_worker.js", "analysis.js"):
        shutil.copy(WEB / f, a.out / f)
    shutil.copytree(WEB / "demo", a.out / "demo", dirs_exist_ok=True)
    (a.out / ".nojekyll").write_text("")
    for page in sorted((WEB / "pages").glob("*.html")):
        if page.name.startswith("_"):      # partials, included by other pages
            continue
        src = re.sub(r"<!--include: (\S+?)-->", lambda m: (WEB / "pages" / m.group(1)).read_text(), page.read_text())
        title = re.match(r"<!--title: (.*?)-->", src).group(1)
        title = f"{title} · Debate Heat"
        (a.out / page.name).write_text(SHELL.format(title=title, body=src.split("-->", 1)[1].strip()))
    print("wrote", a.out, sorted(p.name for p in a.out.iterdir()))


if __name__ == "__main__":
    main()
