# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Parliamentary reference of NRC-TF-IDF readings on windows of consecutive words.

A debate reading on N words is a rank among windows of N consecutive words taken from parliamentary
speeches of the same language (train set). Writes reference_nrc_windows.json: quantiles 0..100 of
arousal and valence per language and window length. Run once (about a minute):

    python tools/debate_heat/build_reference.py [--nrc-project PATH] [--sample 200000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from nrc_text import LENGTHS, REFERENCE, load_model, project_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nrc-project")
    ap.add_argument("--sample", type=int, default=200_000)
    ap.add_argument("--per-length", type=int, default=20_000)
    a = ap.parse_args()
    project = project_dir(a.nrc_project)
    sys_model = load_model(project)
    import nrc_tfidf  # noqa: PLC0415 (on sys.path after load_model)

    df = pd.read_csv(project / "donnees" / "train_texte.csv", usecols=["clean_text", "source"])
    df = df.sample(min(a.sample, len(df)), random_state=0)
    df["lang"] = nrc_tfidf.langue_de(df["source"])
    toks = df["clean_text"].fillna("").astype(str).str.split()
    rng = np.random.default_rng(0)
    out = {"lengths": list(LENGTHS), "source": "train set, windows of consecutive words, NRC-TF-IDF (rc)", "langs": {}}
    for lang in ("fr", "en"):
        out["langs"][lang] = {}
        for n in LENGTHS:
            pool = toks[(df["lang"] == lang) & (toks.str.len() >= n)]
            pool = pool.sample(min(a.per_length, len(pool)), random_state=n)
            texts = []
            for t in pool:
                s = rng.integers(0, len(t) - n + 1)
                texts.append(" ".join(t[s:s + n]))
            r = sys_model.noter(texts, [lang] * len(texts))
            r = r[r["mots_lexique"] > 0]
            q = np.linspace(0, 1, 101)
            out["langs"][lang][str(n)] = {"n": int(len(r)),
                                          "arousal": np.round(np.quantile(r["arousal"], q), 5).tolist(),
                                          "valence": np.round(np.quantile(r["valence"], q), 5).tolist()}
            print(lang, n, len(r), "median A", round(float(r["arousal"].median()), 3), "V", round(float(r["valence"].median()), 3))
    REFERENCE.write_text(json.dumps(out))
    print("wrote", REFERENCE)


if __name__ == "__main__":
    main()
