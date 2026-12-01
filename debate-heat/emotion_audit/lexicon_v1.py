# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Portable lexicon model ("lexicon-v1"): one JSON file, scored identically in Python and in the browser.

A lexicon-v1 file holds, per language, word -> [confidence, valence, arousal] and the context rules
(negation, intensifiers, attenuators within the 3 previous words of the same segment). A speech is cut
into segments (sentence ends and contrast connectives); a segment's value is the confidence-weighted mean
of its scored words; the speech value is the mean of the segment values weighted by segment length.
This reproduces the scoring rule of the tg V4 lexicon (ridge0.1 valence, direct arousal).

The same file is read by web/engine.js, so the platform scores text in the visitor's browser: the text
never leaves the computer. `score` below is the reference implementation, also used by the local API.

    python -m emotion_audit.lexicon_v1 --model site/model/tg_v4.json --text "Ce scandale est inadmissible !"
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
SENT = re.compile(r"[.!?;…]+|\n+|\b(?:mais|pourtant|cependant|however|although|but|nevertheless)\b", re.I)
REACTION = re.compile(r"\([^)]{0,240}(?:applaudissements|rires|protestations|applause|laughter|cheers|heckling|booing)"
                      r"[^)]{0,240}\)", re.I)


@lru_cache(maxsize=4)
def load(path: str) -> dict:
    m = json.loads(Path(path).read_text())
    for lang in m["langs"].values():
        for k in ("neg", "intense", "down"):
            lang[k] = set(lang[k])
    return m


def analyse(text: str, model: dict, lang: str) -> dict:
    """Score one text; returns valence, arousal, words, hits, coverage and the scored events."""
    L, R = model["langs"][lang], model["rules"]
    s = str(text).casefold().replace("’", "'")
    s = REACTION.sub(" ", s)
    segs, events, n = [], [], 0
    for sent in SENT.split(s):
        ts = WORD.findall(sent)
        n += len(ts)
        ev = []
        for i, w in enumerate(ts):
            e = L["words"].get(w)
            if e is None:
                continue
            conf, v, a = e
            prev = ts[max(0, i - R["window"]):i]
            ng = any(t in L["neg"] for t in prev)
            up = any(t in L["intense"] for t in prev)
            dn = any(t in L["down"] for t in prev)
            fac = R["up"] if up else R["down"] if dn else 1.0
            if ng:
                v = R["neg"] * v
            v = float(np.clip(v * fac, -1, 1))
            a = float(np.clip(R["a0"] + (a - R["a0"]) * fac, 0, 1))
            ev.append((conf, v, a, w))
        if ev:
            c = np.array([e[0] for e in ev])
            segs.append((len(ts), float(np.average([e[1] for e in ev], weights=c)), float(np.average([e[2] for e in ev], weights=c))))
            events += [(len(ts), c.sum()) + e for e in ev]
    out = {"words": n, "hits": len(events), "coverage": len(events) / max(n, 1)}
    if not segs:
        return out | {"valence": float("nan"), "arousal": float("nan")}
    w = np.array([g[0] for g in segs], float)
    out["valence"] = float(np.average([g[1] for g in segs], weights=w))
    out["arousal"] = float(np.average([g[2] for g in segs], weights=w))
    return out


def score(texts: list[str], lang: str, model_path: str = "site/model/tg_v4.json") -> np.ndarray:
    m = load(model_path)
    rows = [analyse(t, m, lang) for t in texts]
    return np.array([[r["valence"], r["arousal"]] for r in rows], dtype=float)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="site/model/tg_v4.json")
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--text", required=True)
    a = ap.parse_args()
    print(analyse(a.text, load(a.model), a.lang))
