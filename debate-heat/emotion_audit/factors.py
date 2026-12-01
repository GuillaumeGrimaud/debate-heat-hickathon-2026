# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Explain a gap or a trend with the companion measures provided with the dataset.

Scorer independent: it only needs the score table. For each claim, the standardised score is regressed
on the companion measures (families A, B, F, H of the features dictionary, plus the theme densities of
the thematic dictionary and the procedural flag). The gap (B minus A) or the trend (slope per decade)
is then split into the contribution of each family, sum_j beta_j * delta_j, plus an unexplained rest.

Two nested models keep the reading honest:
  1. context and style only (length, punctuation, interaction, pronouns, stance, theme, procedure):
     how much of the difference comes from *how* and *about what* people speak;
  2. the same plus the affective lexicon (NRC VAD, ctx_*, positive/negative framing): how much of the
     rest is carried by emotional vocabulary. These measures are themselves emotion scores, so their
     share is a consistency check, not an explanation.
GloVe (family D) and the TF-IDF projections are left out: their coordinates cannot be read.
Contributions are associations within the claim's rows, not causal effects.

    python -m emotion_audit.factors --build --data data --meta outputs/audit          # once
    python -m emotion_audit.factors --meta outputs/audit --scores scores.parquet \
        --results outputs/audit/results --name modele_final
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FILES
from .scorer import load_table
from .trials import design

HERE = Path(__file__).parent
LABELS: dict[str, str] = json.loads((HERE / "measures_fr.json").read_text())
THEMES: dict[str, dict[str, list[str]]] = json.loads((HERE / "themes.json").read_text())

FAMILY_NAMES = {
    "longueur": "Longueur et structure", "ponctuation": "Ponctuation et rythme",
    "interaction": "Interaction en séance", "personnes": "Pronoms", "posture": "Posture argumentative",
    "theme": "Thème", "procedure": "Procédure", "affect": "Lexique affectif",
}
CONTEXT_STYLE = ["longueur", "ponctuation", "interaction", "personnes", "posture", "theme", "procedure"]


def family(col: str) -> str:
    if col.startswith("theme_"):
        return "theme"
    if col == "procedural":
        return "procedure"
    if col.startswith(("nrc_", "ctx_")) or col.endswith(("positive_frame_density", "negative_frame_density")):
        return "affect"
    if re.search(r"(person|singular|plural)_density$", col):
        return "personnes"
    if re.search(r"(negation|negations|obligation|possibility|uncertainty|certainty|contrast|cause|conditional)"
                 r"(_word_fraction|_density)$", col):
        return "posture"
    if re.search(r"address|applause|laughter|interruption|bracket", col):
        return "interaction"
    if re.search(r"question|exclamation|ellipsis|period|comma|colon|dash|quot|parenthesis|punctuation", col):
        return "ponctuation"
    return "longueur"


def theme_label(col: str) -> str:
    return "Thème : " + col[len("theme_"):]


def label(col: str) -> str:
    if col.startswith("theme_"):
        return theme_label(col)
    if col == "procedural":
        return "Discours de procédure (amendements, présidence de séance)"
    return LABELS.get(col, col)


# --------------------------------------------------------------------------------------------- build
def _theme_regex(terms: list[str]) -> re.Pattern:
    alt = "|".join(re.escape(t.lower()) for t in sorted(terms, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)")


def build(data_dir: Path, meta_dir: Path, chunksize: int = 100_000) -> None:
    """Write meta_dir/measures.parquet: companion measures + theme densities for the audited speeches."""
    meta = pd.read_parquet(meta_dir / "meta.parquet", columns=["split", "id", "lang", "words"])
    cols = list(LABELS)
    parts = []
    for split, name in FILES.items():
        ids = set(meta.loc[meta["split"] == split, "id"])
        for ch in pd.read_csv(data_dir / name, usecols=["id"] + cols, chunksize=chunksize):
            ch["id"] = ch["id"].astype("int64").astype(str)
            ch = ch[ch["id"].isin(ids)].drop_duplicates("id")
            ch = ch.astype({c: "float32" for c in cols}).assign(split=split)
            parts.append(ch)
    m = meta.merge(pd.concat(parts, ignore_index=True), on=["split", "id"], how="left")
    texts = pd.read_parquet(meta_dir / "texts.parquet")
    m = m.merge(texts, on=["split", "id"], how="left")
    low = m["text"].fillna("").str.lower()
    words = m["words"].clip(lower=1).to_numpy()
    for theme, terms in THEMES.items():
        col = np.zeros(len(m), dtype="float32")
        for lang, key in (("fr", "fr"), ("en", "en")):
            sel = (m["lang"] == lang).to_numpy()
            rx = _theme_regex(terms[key])
            col[sel] = low[sel].str.count(rx).to_numpy() / words[sel] * 100
        m[f"theme_{theme}"] = col
        print(theme, "share of speeches with a hit:", round(float((col > 0).mean()), 3), flush=True)
    m.drop(columns=["text", "lang", "words"]).to_parquet(meta_dir / "measures.parquet", index=False)


# ----------------------------------------------------------------------------------------- decompose
def _prepare(X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    X = X.astype("float64")
    X = X.loc[:, X.std() > 1e-9]
    lo, hi = X.quantile(0.001), X.quantile(0.999)
    X = X.clip(lo, hi, axis=1)
    X = X.fillna(X.mean())
    Z = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy()
    return Z, list(X.columns)


def _fit(y: np.ndarray, Z: np.ndarray, ridge: float = 1e-3) -> tuple[np.ndarray, float]:
    n = len(y)
    A = np.c_[np.ones(n), Z]
    reg = ridge * n * np.eye(A.shape[1])
    reg[0, 0] = 0
    beta = np.linalg.solve(A.T @ A + reg, A.T @ y)
    r2 = 1 - np.var(y - A @ beta) / np.var(y)
    return beta[1:], float(r2)


def _delta(d: pd.DataFrame, values: np.ndarray, claim: dict) -> np.ndarray:
    """Gap: mean in B minus mean in A. Trend: OLS slope per decade."""
    k = d["key"].to_numpy(float)
    if claim["type"] == "gap":
        return values[k == 1].mean(0) - values[k == 0].mean(0)
    kc = k - k.mean()
    return kc @ (values - values.mean(0)) / (kc @ kc)


def _ends(d: pd.DataFrame, X: pd.DataFrame, claim: dict) -> tuple[pd.Series, pd.Series]:
    """Means in natural units on both sides: A and B, or the first and last three years."""
    if claim["type"] == "gap":
        k = d["key"].to_numpy() == 1
        return X[~k].mean(), X[k].mean()
    y0, y1 = claim["periode"]
    yr = d["year"].to_numpy()
    return X[yr <= y0 + 2].mean(), X[yr >= y1 - 2].mean()


def decompose(claim: dict, df: pd.DataFrame, n_max: int = 200_000, seed: int = 0, top: int = 8) -> dict:
    d = design(claim, df)
    if len(d) > n_max:
        d = d.sample(n_max, random_state=seed)
    cols = [c for c in df.columns if c in LABELS or c.startswith("theme_") or c == "procedural"]
    raw = d[cols].astype("float64")
    y = d["y"].to_numpy(float)
    total = float(_delta(d, y[:, None], claim)[0])
    out = {"n": int(len(d)), "total": round(total, 4), "models": {}}
    a_mean, b_mean = _ends(d, raw, claim)
    for name, fams in (("style", CONTEXT_STYLE), ("complet", CONTEXT_STYLE + ["affect"])):
        use = [c for c in cols if family(c) in fams]
        Z, kept = _prepare(raw[use])
        beta, r2 = _fit(y, Z)
        contrib = beta * _delta(d, Z, claim)
        fam = pd.Series(contrib, index=[family(c) for c in kept]).groupby(level=0).sum()
        order = np.argsort(-np.abs(contrib))[:top]
        out["models"][name] = {
            "r2": round(r2, 3),
            "families": [{"key": f, "label": FAMILY_NAMES[f], "contrib": round(float(fam.get(f, 0.0)), 4)} for f in fams],
            "rest": round(total - float(contrib.sum()), 4),
            "top": [{"col": kept[i], "label": label(kept[i]), "family": family(kept[i]), "contrib": round(float(contrib[i]), 4),
                     "a": round(float(a_mean[kept[i]]), 4), "b": round(float(b_mean[kept[i]]), 4)} for i in order],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="extract the companion measures once")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--meta", type=Path, default=Path("outputs/audit"))
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--valence-col", default="valence")
    ap.add_argument("--arousal-col", default="arousal")
    ap.add_argument("--results", type=Path, default=Path("outputs/audit/results"))
    ap.add_argument("--name")
    ap.add_argument("--windows", action="store_true", help="also the 5-year windows (slower)")
    a = ap.parse_args()
    if a.build:
        build(a.data, a.meta)
        return
    meta = pd.read_parquet(a.meta / "meta.parquet")
    meas = pd.read_parquet(a.meta / "measures.parquet")
    df = meta.merge(load_table(a.scores, a.valence_col, a.arousal_col), on=["split", "id"], how="inner")
    df = df.merge(meas, on=["split", "id"], how="left")
    df["procedural"] = df["procedural"].astype(float)
    audit = json.loads((a.results / a.name / "audit.json").read_text())
    res = {}
    for r in audit["claims"]:
        c = r["claim"]
        if r["verdict"] == "non identifiable" or (c.get("fenetre") and not a.windows):
            continue
        res[c["id"]] = decompose(c, df)
        m = res[c["id"]]["models"]
        print(f"{c['id']:<34} total={res[c['id']]['total']:+.3f} r2={m['style']['r2']:.2f}/{m['complet']['r2']:.2f} "
              f"rest={m['style']['rest']:+.3f}/{m['complet']['rest']:+.3f}", flush=True)
    (a.results / a.name / "factors.json").write_text(json.dumps(res, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
