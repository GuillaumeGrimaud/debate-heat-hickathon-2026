# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Pluggable scorers. The audit never assumes a particular model.

* A score table (parquet/csv) with columns split, id, valence, arousal (names configurable): any model.
* Optionally a callable "module:function" with signature f(texts: list[str], lang: str) -> array (n, 2)
  [valence, arousal], NaN allowed. It enables the tests that re-score modified texts.
"""
from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

TOKEN = re.compile(r"\S+")


@dataclass
class Scorer:
    name: str
    table: pd.DataFrame                       # split, id, valence, arousal
    fn: Callable | None = None                # texts, lang -> (n, 2)
    cross_lingual: bool = False               # True only if FR and EN scores share one calibrated scale
    note: str = ""
    cache: dict = field(default_factory=dict)

    def rescore(self, texts: list[str], lang: str) -> np.ndarray:
        return np.asarray(self.fn(list(texts), lang), dtype=float)


def load_table(path: Path, valence: str = "valence", arousal: str = "arousal") -> pd.DataFrame:
    t = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    t = t.rename(columns={valence: "valence", arousal: "arousal"})
    t["id"] = t["id"].astype(str).str.replace(r"\.0$", "", regex=True)
    if "split" not in t:
        t["split"] = "train"
    return t[["split", "id", "valence", "arousal"]]


def load_callable(spec: str | None) -> Callable | None:
    if not spec:
        return None
    module, func = spec.split(":")
    return getattr(importlib.import_module(module), func)


def mask_words(texts: list[str], patterns: list[str]) -> list[str]:
    """Delete the listed words / regexes (placebo test). Generic: works for any text scorer."""
    rx = re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
    return [re.sub(r"\s+", " ", rx.sub(" ", t)) for t in texts]


def drop_tokens(texts: list[str], rate: float, seed: int) -> list[str]:
    """Delete a random share of tokens (input-noise test)."""
    rng = np.random.default_rng(seed)
    out = []
    for t in texts:
        tok = TOKEN.findall(t)
        keep = rng.random(len(tok)) >= rate
        out.append(" ".join(w for w, k in zip(tok, keep) if k))
    return out
