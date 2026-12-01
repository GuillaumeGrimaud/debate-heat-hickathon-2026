# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Extract `id` + `clean_text` of one parliament to a small parquet (text is needed by the
TF-IDF of gg_senat_pseudolabel.py; the big CSVs are too slow to re-read every run).

Output: <GG_DATA_DIR>/{train,test}_<source>_text.parquet (git-ignored, never committed).

Usage:
    python scripts/gg_prep_text.py                 # Senate (default)
    python scripts/gg_prep_text.py --source assemblee
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("GG_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
FILES = {"train": "x_train_final.csv", "test": "x_test_final.csv"}


def extract(name: str, source: str, chunksize: int = 200_000) -> Path:
    parts = [c[c["source"] == source][["id", "clean_text"]]
             for c in pd.read_csv(DATA / FILES[name], usecols=["id", "source", "clean_text"],
                                  chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True)
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    out = DATA / f"{name}_{source}_text.parquet"
    df.to_parquet(out, index=False)
    print(f"{name}: {len(df)} rows -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="senat",
                    choices=["assemblee", "senat", "uk_commons", "us_congress"])
    args = ap.parse_args()
    for name in FILES:
        extract(name, args.source)


if __name__ == "__main__":
    main()
