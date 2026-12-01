# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Build the speech metadata used by the audit (scorer independent) from the provided CSV files.

One row per distinct speech (train + test; placeholders and exact duplicates within a parliament
removed). Columns: id, split, source, lang, date, year, words, lenbin, chamber, procedural flag,
provided NRC means, a few companion measures used for the composition decomposition. Texts are
stored separately (texts.parquet) because only the re-scoring tests need them.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {"train": "x_train_final.csv", "test": "x_test_final.csv"}
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
CHAMBER = {"assemblee": "basse", "senat": "haute", "uk_commons": "basse"}
LENBINS = [-1, 10, 30, 60, 120, 250, 1e9]
LENBIN_NAMES = ["<=10", "11-30", "31-60", "61-120", "121-250", ">250"]
COMPOSITION = ["question_density", "exclamation_density", "en_pronoun_we_density",
               "en_pronoun_you_density", "en_negation_density", "numeric_token_fraction"]

PLACEHOLDER = re.compile(r"^\(?\s*(intervention\s+)?(uniquement\s+disponible|disponible\s+uniquement)\s+en\s+vid[ée]o",
                         re.IGNORECASE)
US_SPEAKER = re.compile(r"^(mr|mrs|ms|miss|dr)\.\s+[a-z'\-\s]+\.\s+", re.IGNORECASE)
# Procedural speech: amendment handling and chairing of the sitting (strict patterns, see the fiche).
PROC_FR = (r"(?:\bamendements?\s+n[°o]|\brectifi[ée]e?s?\b|\bsous-amendements?\b|\balin[ée]as?\b|\bins[ée]rer\b"
           r"|\br[ée]dig[ée]e?s?\b|\blibell[ée]e?s?\b|\bexplications? de vote\b|\bscrutin public\b|\bl'article\s+\d+"
           r"|\bla parole est (?:à|a)\b|\bje mets aux voix\b|\bla séance est (?:ouverte|levée|suspendue|reprise)\b"
           r"|\bquel est l'avis\b)")
PROC_EN = (r"unanimous consent|\bcloture\b|quorum|\bthe clerk\b|\bi yield\b|\byield back\b|\brecorded vote\b"
           r"|\bamendment no\b|\bsuspend the rules\b|\bmotion to\b|\bwithout objection\b|\bthe question is\b"
           r"|\bpro tempore\b|\bpresiding officer\b|\bstand in recess\b|\bmorning business\b|\bthe yeas and nays\b"
           r"|\bpoint of order\b|\bi beg to move\b|\bquestion put\b|\bthe house divided\b|\bordered, that\b"
           r"|\bdeferred division\b")
US_HOUSE = (r"\b(?:Mr|Madam|Mrs|Ms)\.? (?:Speaker|Chair(?:man|woman)?)\b|\bgentle(?:man|woman|lady) from\b"
            r"|\bSpeaker pro tempore\b")
US_SENATE = r"\b(?:Mr|Madam)\.? President\b|\bSenator from\b|\bPresiding Officer\b|\bthe Senate floor\b"


def _norm(text: pd.Series) -> pd.Series:
    t = text.str.strip().str.replace(r"\s+", " ", regex=True).str.replace(US_SPEAKER, "", regex=True)
    return t.str.lower()


def build(data_dir: Path, out_dir: Path, chunksize: int = 200_000) -> None:
    """Write out_dir/meta.parquet and out_dir/texts.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["id", "source", "date", "clean_text", "log_n_words", "nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean"]
    metas, texts = [], []
    for split, name in FILES.items():
        seen: set[tuple[str, int]] = set()
        for ch in pd.read_csv(data_dir / name, usecols=keep + COMPOSITION, chunksize=chunksize):
            text = ch["clean_text"].fillna("").astype(str)
            key = pd.util.hash_pandas_object(_norm(text), index=False).to_numpy()
            dup = np.array([(s, k) in seen for s, k in zip(ch["source"], key)])
            seen.update(zip(ch["source"], key))
            ok = ~dup & ~text.str.match(PLACEHOLDER).to_numpy()
            ch, text = ch[ok], text[ok]
            low = text.str.lower()
            m = pd.DataFrame({"id": ch["id"].astype("int64").astype(str), "split": split, "source": ch["source"]})
            m["lang"] = m["source"].map(LANG)
            m["date"] = pd.to_datetime(ch["date"], errors="coerce")
            m["year"] = m["date"].dt.year
            m["words"] = np.expm1(ch["log_n_words"]).round()
            m["nrc_n"] = np.expm1(ch["nrc_hit_count_log"]).round()
            m["nrc_V"], m["nrc_A"] = ch["nrc_V_mean"], ch["nrc_A_mean"]
            for c in COMPOSITION:
                m[c] = ch[c].astype("float32")
            m["procedural"] = np.where(m["lang"] == "fr", low.str.contains(PROC_FR), low.str.contains(PROC_EN))
            m["chamber"] = m["source"].map(CHAMBER)
            us = (m["source"] == "us_congress").to_numpy()
            h, s = text.str.contains(US_HOUSE).to_numpy(), text.str.contains(US_SENATE).to_numpy()
            m.loc[us & h & ~s, "chamber"] = "basse"
            m.loc[us & s & ~h, "chamber"] = "haute"
            metas.append(m)
            texts.append(pd.DataFrame({"id": m["id"].to_numpy(), "split": split, "text": text.to_numpy()}))
    meta = pd.concat(metas, ignore_index=True)
    meta["lenbin"] = pd.cut(meta["words"], LENBINS, labels=LENBIN_NAMES).astype(str)
    meta.to_parquet(out_dir / "meta.parquet", index=False)
    pd.concat(texts, ignore_index=True).to_parquet(out_dir / "texts.parquet", index=False)
    print(meta.groupby("source").agg(n=("id", "size"), proc=("procedural", "mean")).round(3))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("outputs/audit"))
    a = ap.parse_args()
    build(a.data, a.out)
