# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Parliamentary reference distributions for the platform, computed with a portable lexicon-v1 model.

A sample of speeches per parliament is scored with the same engine as the browser. For each language,
parliament and length bin, the file stores 101 quantiles of valence, arousal and lexical coverage, so
that a new speech can be placed as "more intense than 82 % of parliamentary speeches of the same length".
Length matters: a mean over 2,000 words is far less extreme than over 20 words.

    python -m emotion_audit.reference --meta outputs/audit --model site/model/tg_v4.json \
        --out site/model/reference_tg_v4.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .lexicon_v1 import analyse, load

LENBINS = [0, 10, 30, 60, 120, 250, 10**9]
LENBIN_NAMES = ["<=10", "11-30", "31-60", "61-120", "121-250", ">250"]
GROUPS = {"fr": ["assemblee", "senat"], "en": ["uk_commons", "us_congress"]}
Q = np.linspace(0, 1, 101)


def build(meta_dir: Path, model_path: Path, n_per_source: int, seed: int) -> dict:
    model = load(str(model_path))
    meta = pd.read_parquet(meta_dir / "meta.parquet", columns=["split", "id", "source", "lang", "procedural"])
    texts = pd.read_parquet(meta_dir / "texts.parquet")
    d = meta.merge(texts, on=["split", "id"])
    d = pd.concat([g.sample(min(n_per_source, len(g)), random_state=seed) for _, g in d.groupby("source")])
    rows = [analyse(t, model, lang) for t, lang in zip(d["text"], d["lang"])]
    r = pd.DataFrame(rows, index=d.index)[["words", "hits", "coverage", "valence", "arousal"]]
    d = d.join(r)
    d["lenbin"] = pd.cut(d["words"], LENBINS, labels=LENBIN_NAMES, right=True).astype(str)
    out = {"model": model["name"], "n_per_source": n_per_source, "lenbins": LENBINS[1:-1], "lenbin_names": LENBIN_NAMES,
           "langs": {}}
    for lang, sources in GROUPS.items():
        dl = d[d["lang"] == lang]
        ok = dl.dropna(subset=["valence"])
        entry = {"sd": {ax: round(float(ok[ax].std()), 5) for ax in ("valence", "arousal")},
                 "mean": {ax: round(float(ok[ax].mean()), 5) for ax in ("valence", "arousal")},
                 "procedural_share": round(float(dl["procedural"].mean()), 4), "groups": {}}
        for grp in ["all"] + sources:
            g = ok if grp == "all" else ok[ok["source"] == grp]
            entry["groups"][grp] = {"n": int(len(g)), "bins": {}}
            for b in LENBIN_NAMES:
                gb = g[g["lenbin"] == b]
                if len(gb) < 200:
                    continue
                entry["groups"][grp]["bins"][b] = {"n": int(len(gb)), **{ax: np.round(np.quantile(gb[ax], Q), 5).tolist()
                                                                        for ax in ("valence", "arousal", "coverage")}}
        out["langs"][lang] = entry
        print(lang, entry["sd"], {g: v["n"] for g, v in entry["groups"].items()}, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=Path("outputs/audit"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=25_000, help="speeches sampled per parliament")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ref = build(a.meta, a.model, a.n, a.seed)
    a.out.write_text(json.dumps(ref, separators=(",", ":")))


if __name__ == "__main__":
    main()
