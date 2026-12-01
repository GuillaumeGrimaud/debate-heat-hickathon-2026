# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Model-agnostic explanations of a gap.

1. Lexical surrogate: ridge regression of the scorer's (standardised) output on relative word
   frequencies, fitted on the claim's speeches. The gap is then decomposed word by word,
   contribution_w = beta_w * (mean f_B(w) - mean f_A(w)), and words are grouped into families
   (procedure, address, tokenisation artefacts, substance). Fidelity is reported twice: held-out R^2
   and the share of the observed gap that the surrogate reproduces. A low fidelity means the scorer
   is not well summarised by words, and the word shift must not be over-read.
2. Composition (Oaxaca-Blinder, pooled coefficients): part of the gap due to differences in length,
   procedural share, punctuation, pronouns, negation and numbers between the two groups.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge

from .trials import MASKS

PROC_WORDS = set("""amendement amendements sous-amendement alinéa alinéas article articles rectifié rectifiée
insérer rédigé rédigée libellé scrutin vote voix séance commission avis défavorable favorable retrait retiré
adopté adoptée rejeté sagesse parole amendment amendments clerk consent unanimous quorum cloture motion yield
yields recorded vote votes division order ordered bill clause clauses resolution recess tempore objection
question put deferred""".split())
FAMILY_ORDER = ["procédure", "adresse", "artefact", "fond"]


def family(word: str, lang: str) -> str:
    if len(word) <= 1 or word in {"qu", "l", "d", "c", "m", "j", "n", "s", "t"}:
        return "artefact"
    if word in PROC_WORDS:
        return "procédure"
    if any(re.fullmatch(p.replace(r"\b", ""), word) for p in MASKS["adresse"][lang] + MASKS["institution"][lang]):
        return "adresse"
    return "fond"


def surrogate_shift(d: pd.DataFrame, claim: dict, texts: pd.DataFrame, n: int = 15000, seed: int = 0,
                    top: int = 12) -> dict:
    lang = d["lang"].iloc[0]
    if claim["type"] == "trend":
        y0, y1 = claim["periode"]
        d = d[(d["year"] <= y0 + 4) | (d["year"] >= y1 - 4)].copy()
        d["key"] = (d["year"] >= y1 - 4).astype(float)
    s = pd.concat([g.sample(min(n, len(g)), random_state=seed) for _, g in d.groupby("key")])
    s = s.merge(texts, on=["split", "id"], how="left")
    s["text"] = s["text"].fillna("").str.replace("’", "'")
    cv = CountVectorizer(lowercase=True, token_pattern=r"(?u)[^\W\d_]+", min_df=10, max_features=40000)
    C = cv.fit_transform(s["text"])
    tot = np.asarray(C.sum(1)).ravel()
    F = sparse.diags(1.0 / np.maximum(tot, 1)) @ C
    F = sparse.csr_matrix(F)
    y = s["y"].to_numpy()
    rng = np.random.default_rng(seed)
    test = rng.random(len(y)) < 0.2
    fits = []
    for alpha in (1e-3, 1e-2, 1e-1, 1.0):     # penalty chosen on held-out R^2
        m = Ridge(alpha=alpha).fit(F[~test], y[~test])
        fits.append((1 - np.mean((y[test] - m.predict(F[test])) ** 2) / np.var(y[test]), alpha, m))
    r2, alpha, model = max(fits, key=lambda f: f[0])
    b = s["key"].to_numpy() == 1
    df_ = np.asarray(F[b].mean(0)).ravel() - np.asarray(F[~b].mean(0)).ravel()
    contrib = model.coef_ * df_
    words = cv.get_feature_names_out()
    gap_obs = float(y[b].mean() - y[~b].mean())
    w = pd.DataFrame({"word": words, "contribution": contrib, "beta": model.coef_, "delta_freq": df_})
    w["family"] = [family(x, lang) for x in w["word"]]
    fam = w.groupby("family")["contribution"].sum().reindex(FAMILY_ORDER).fillna(0.0)
    order = w.reindex(w["contribution"].abs().sort_values(ascending=False).index)
    return {"r2_heldout": float(r2), "alpha": alpha, "gap_observed_raw": gap_obs, "gap_surrogate": float(contrib.sum()),
            "fidelity_gap": float(contrib.sum() / gap_obs) if gap_obs else float("nan"),
            "families": {k: round(float(v), 4) for k, v in fam.items()},
            "top": order.head(2 * top)[["word", "family", "contribution", "beta", "delta_freq"]].round(5).to_dict("records"),
            "n": int(len(s))}


COMP_FEATURES = {"longueur": "lenbin", "procédure": ["procedural"], "ponctuation": ["question_density", "exclamation_density"],
                 "pronoms": ["en_pronoun_we_density", "en_pronoun_you_density"], "négation": ["en_negation_density"],
                 "nombres": ["numeric_token_fraction"]}


def oaxaca(d: pd.DataFrame, claim: dict) -> dict:
    if claim["type"] == "trend":
        y0, y1 = claim["periode"]
        d = d[(d["year"] <= y0 + 4) | (d["year"] >= y1 - 4)].copy()
        d["key"] = (d["year"] >= y1 - 4).astype(float)
    blocks, names = [], []
    for fam, cols in COMP_FEATURES.items():
        if cols == "lenbin":
            X = pd.get_dummies(d["lenbin"], drop_first=True, dtype=float)
        else:
            X = d[cols].astype(float).fillna(0.0)
        blocks.append(X.to_numpy())
        names += [fam] * X.shape[1]
    X = np.hstack(blocks)
    b = d["key"].to_numpy() == 1
    Xf = np.hstack([np.ones((len(d), 1)), b[:, None].astype(float), X])
    beta = np.linalg.lstsq(Xf, d["y"].to_numpy(), rcond=None)[0][2:]
    explained = (X[b].mean(0) - X[~b].mean(0)) * beta
    gap = float(d.loc[b, "y"].mean() - d.loc[~b, "y"].mean())
    parts = pd.Series(explained, index=names).groupby(level=0).sum().reindex(list(COMP_FEATURES)).round(4)
    return {"gap_raw": gap, "explained": parts.to_dict(), "unexplained": round(gap - float(parts.sum()), 4)}
