# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Adapter: Thomas's corpus-learned lexicon V4 (branch tg/affective-intelligence) as a text scorer.

Used only as a PROVISIONAL instrument to illustrate the audit. Env: TG_CODE (folder tg_affect_v4 with
run.py and anchors.py), TG_RUNS (folder runs/tg_affect_v4 with fr/ and en/ lexicon.csv). Measures:
ridge0.1_V_mean (valence) and direct_A_mean (arousal), as in the handoff report.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_POOLS: dict = {}
V_COL, A_COL = "ridge0.1_V_mean", "direct_A_mean"


def _v4():
    code = os.environ.get("TG_CODE", "tg_affect_v4")
    if code not in sys.path:
        sys.path.insert(0, code)
    import run as v4  # noqa: E402  (module of the tg branch)
    return v4


def _pool(lang: str):
    if lang not in _POOLS:
        v4 = _v4()
        lex = pd.read_csv(Path(os.environ.get("TG_RUNS", "runs/tg_affect_v4")) / lang / "lexicon.csv")
        cols = [m + "_" + a for m in v4.MODELS for a in ["V", "A"]]
        look = {w: (float(c), bool(s), bool(n), np.array(v).reshape(-1, 2))
                for w, c, s, n, *v in lex[["word", "confidence", "seed", "neutral"] + cols].itertuples(index=False, name=None)}
        _POOLS[lang] = mp.get_context("fork").Pool(int(os.environ.get("AUDIT_WORKERS", "4")), initializer=v4.init,
                                                    initargs=(look, lang))
    return _POOLS[lang]


def score(texts: list[str], lang: str) -> np.ndarray:
    v4 = _v4()
    rows = _pool(lang).map(v4.extract, texts, chunksize=128)
    return np.array([[r.get(V_COL, np.nan), r.get(A_COL, np.nan)] for r in rows], dtype=float)


def export(out: Path, min_conf: float = 0.30) -> None:
    """Write the V4 lexicon in the portable lexicon-v1 format (see emotion_audit/lexicon_v1.py)."""
    code = os.environ.get("TG_CODE", "tg_affect_v4")
    if code not in sys.path:
        sys.path.insert(0, code)
    from anchors import DOWN, INTENSE, NEG  # noqa: E402  (module of the tg branch)
    langs = {}
    for lang in ("fr", "en"):
        lex = pd.read_csv(Path(os.environ.get("TG_RUNS", "runs/tg_affect_v4")) / lang / "lexicon.csv")
        lex = lex[(lex["confidence"] >= min_conf) & ~lex["neutral"].astype(bool)]
        langs[lang] = {"words": {w: [round(float(c), 3), round(float(v), 4), round(float(a), 4)]
                                 for w, c, v, a in lex[["word", "confidence", "ridge0.1_V", "direct_A"]].itertuples(index=False)},
                       "neg": sorted(NEG[lang]), "intense": sorted(INTENSE[lang]), "down": sorted(DOWN[lang])}
    model = {"format": "lexicon-v1", "name": "tg_v4", "label": "Lexique tg V4 (instrument provisoire)",
             "source": "branch tg/affective-intelligence, runs/tg_affect_v4 (ridge0.1 valence, direct arousal)",
             "rules": {"window": 3, "neg": -0.65, "up": 1.25, "down": 0.72, "a0": 0.22}, "langs": langs}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Export the V4 lexicon as lexicon-v1 JSON")
    ap.add_argument("--out", type=Path, default=Path("site/model/tg_v4.json"))
    export(ap.parse_args().out)
