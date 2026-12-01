# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Text-level cleaning flags for train and test (the text itself is not kept).

For every row we compute:
    text_key        normalised text (lower-case, spaces collapsed, US speaker prefix such as
                    "Mr. REID." removed) hashed to int64: identical speeches share a key
    is_duplicate    the (source, text_key) pair was already seen earlier in the same file
    is_placeholder  the text is an empty placeholder ("Intervention uniquement disponible en vidéo",
                    "(disponible uniquement en vidéo)"), i.e. no actual speech
    n_copies        number of rows sharing (source, text_key) in the file

Cleaning policy (applied in gg_unsup_score.py):
    - train: placeholders and duplicates are excluded from the rows used to fit the prior
      and from the held-out rows used for tau2 / the self-check (no leakage through copies);
    - test: every row is kept and predicted (one prediction per id is required).

Output: data/{train,test}_textflags.parquet (git-ignored).

Usage:
    python scripts/gg_clean_text.py
"""
from __future__ import annotations

import re
import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("GG_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
FILES = {"train": "x_train_final.csv", "test": "x_test_final.csv"}

PLACEHOLDER = re.compile(
    r"^\(?\s*(intervention\s+)?(uniquement\s+disponible|disponible\s+uniquement)\s+en\s+vid[ée]o",
    flags=re.IGNORECASE,
)
US_SPEAKER = re.compile(r"^(mr|mrs|ms|miss|dr)\.\s+[a-z'\-\s]+\.\s+", flags=re.IGNORECASE)
SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    t = SPACES.sub(" ", text.strip())
    t = US_SPEAKER.sub("", t)
    return t.lower()


def flags(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / FILES[name], usecols=["id", "clean_text", "source"])
    text = df["clean_text"].fillna("").astype(str)
    norm = text.map(normalise)
    out = pd.DataFrame({
        "id": df["id"].astype("int64"),
        "text_key": pd.util.hash_pandas_object(norm, index=False).astype("int64"),
        "is_placeholder": text.str.match(PLACEHOLDER),
    })
    grp = [df["source"], out["text_key"]]
    out["is_duplicate"] = pd.DataFrame({"s": df["source"], "k": out["text_key"]}).duplicated()
    out["n_copies"] = out.groupby(grp)["id"].transform("size").astype("int32")
    return out


def main() -> None:
    for name in FILES:
        f = flags(name)
        f.to_parquet(DATA / f"{name}_textflags.parquet", index=False)
        print(f"{name}: {len(f)} rows | placeholders {int(f.is_placeholder.sum())} | "
              f"duplicates {int(f.is_duplicate.sum())} | kept for fitting "
              f"{int((~f.is_placeholder & ~f.is_duplicate).sum())}")


if __name__ == "__main__":
    main()
