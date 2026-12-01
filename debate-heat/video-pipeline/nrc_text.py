# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Text part of the Debate Heat index: the NRC-TF-IDF model of rc's "attaque thermomètre" project.

The NRC VAD lexicon is licensed for non-commercial use and must not be redistributed, so it never
enters this repository: the model is imported from its own folder, given by --nrc-project or the
NRC_PROJECT environment variable. Only scores (and the effect of a handful of words) are written out.

Scales: valence in [-1, 1], arousal in [0, 1] (see nrc_tfidf.py in that project).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference_nrc_windows.json"
DEFAULT_PROJECT = Path.home() / "Documents" / "Hackathon" / "Projet attaque thermometre"
# Window lengths (in words) of the parliamentary reference; a reading uses the nearest one below.
LENGTHS = (10, 20, 30, 45, 60, 90, 120)
# Noise model of the NRC mean (gg, docs/experiments/2026-11-27_gg_score-non-supervise.md): a reading on
# n lexicon words carries n / (n + K) of signal for arousal. Used as the reliability of the text part.
K_AROUSAL = 63
WORD = re.compile(r"(?u)\b[^\W\d_]+(?:-[^\W\d_]+)*\b")


def project_dir(arg: str | None = None) -> Path:
    p = Path(arg or os.environ.get("NRC_PROJECT") or DEFAULT_PROJECT)
    if not (p / "modeles_attaquables" / "nrc_tfidf.py").exists():
        raise SystemExit(f"NRC-TF-IDF model not found in {p} (give --nrc-project or set NRC_PROJECT)")
    return p


def load_model(project: Path):
    sys.path.insert(0, str(project / "modeles_attaquables"))
    import nrc_tfidf  # noqa: PLC0415 (lives outside the repository, see module docstring)
    return nrc_tfidf.charger()


class TextScorer:
    """NRC-TF-IDF readings of short texts, placed among parliamentary windows of the same length."""

    def __init__(self, project: Path, lang: str):
        self.model = load_model(project)
        self.lang = lang
        ref = json.loads(REFERENCE.read_text())
        self.ref = ref["langs"][lang]
        self.med = {"arousal": self.ref["60"]["arousal"][50], "valence": self.ref["60"]["valence"][50]}
        p = self.model.parts_[lang]
        self.vocab = p["vec"].vocabulary_
        self.idf = p["tfidf"].idf_
        self.val = p["valence"]
        self.aro = p["arousal"]

    def _bin(self, n: int) -> dict:
        key = max([x for x in LENGTHS if x <= max(n, LENGTHS[0])])
        return self.ref[str(key)]

    @staticmethod
    def pct(qs: list[float], x: float) -> float:
        """Rank (0-100) of x among the reference quantiles qs[0..100]."""
        if x <= qs[0]:
            return 0.0
        if x >= qs[-1]:
            return 100.0
        i = int(np.searchsorted(qs, x))
        lo, hi = qs[i - 1], qs[i]
        return (i - 1) + ((x - lo) / (hi - lo) if hi > lo else 0.5)

    def read(self, text: str) -> dict | None:
        """{a, v (ranks 0-100), n_words, hits, rel (0-1)} or None when no lexicon word is present."""
        r = self.model.noter([text], [self.lang]).iloc[0]
        n = len(WORD.findall(text))
        hits = int(r["mots_lexique"])
        if hits == 0:
            return None
        b = self._bin(n)
        return {"a": self.pct(b["arousal"], r["arousal"]), "v": self.pct(b["valence"], r["valence"]),
                "raw_a": float(r["arousal"]), "raw_v": float(r["valence"]),
                "n_words": n, "hits": hits, "rel": hits / (hits + K_AROUSAL)}

    def events(self, text: str, keep: float = 0.15) -> list[dict]:
        """Words of the text that move the temperature most, with their character offsets.

        Only words whose effect on the temperature is at least `keep` are returned (a few per passage),
        so the lexicon itself is not republished. Effect = (arousal - median) - 0.3 * (valence - median) / 2,
        the same formula as the site."""
        hits = []
        for m in WORD.finditer(text):
            j = self.vocab.get(m.group(0).lower())
            if j is not None:
                hits.append((m, j))
        if not hits:
            return []
        # TF-IDF weight of each occurrence: sublinear tf of the word in this text times idf, shared out.
        counts: dict[int, int] = {}
        for _, j in hits:
            counts[j] = counts.get(j, 0) + 1
        w = {j: (1 + np.log(c)) * self.idf[j] for j, c in counts.items()}
        tot = sum(w.values())
        out = []
        for m, j in hits:
            a, v = float(self.aro[j]), float(self.val[j])
            d = (a - self.med["arousal"]) - 0.3 * (v - self.med["valence"]) / 2
            if abs(d) >= keep:
                out.append({"w": m.group(0).lower(), "at": m.start(), "len": len(m.group(0)),
                            "a": round(a, 2), "v": round(v, 2), "weight": round(w[j] / counts[j] / tot, 4)})
        return out
