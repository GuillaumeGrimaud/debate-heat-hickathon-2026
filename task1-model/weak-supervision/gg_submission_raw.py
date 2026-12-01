# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Raw submission for the whole test set: provided NRC lexicon means, untouched.

Hypothesis tested by this submission (see docs/experiments/2026-11-27_gg_score-non-supervise.md):
the target `<dim>_chunks_weighted_mean` is (close to) the provided `nrc_<d>_mean`, since a chunk
mean weighted by matched-token counts equals the global mean of matched scores. No rescaling:
under Lin's CCC any change of mean / spread would cost points if the hypothesis holds.

Reads the raw CSV directly (only 3 columns) so it runs without the parquet prep step.

Usage:
    python scripts/gg_submission_raw.py [--test data/x_test_final.csv] [--out outputs/gg_raw_all.csv]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = {"nrc_V_mean": "valence_chunks_weighted_mean", "nrc_A_mean": "arousal_chunks_weighted_mean"}


def build(test_csv: Path, template_csv: Path) -> pd.DataFrame:
    """Map nrc means onto the template ids, in the template's order; fail loudly on any mismatch."""
    x = pd.read_csv(test_csv, usecols=["id", *COLUMNS])
    tpl = pd.read_csv(template_csv)
    assert x["id"].is_unique, "duplicate ids in test features"
    assert set(tpl["id"]) == set(x["id"]), "test ids differ from the submission template"
    sub = tpl[["id"]].merge(x.rename(columns=COLUMNS), on="id", how="left", validate="1:1")
    assert list(sub.columns) == list(tpl.columns), "column names / order differ from the template"
    assert not sub.isna().any().any(), "missing predictions"
    return sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=Path(os.environ.get("GG_DATA_DIR", ROOT / "data")) / "x_test_final.csv")
    ap.add_argument("--template", type=Path, default=Path(os.environ.get("GG_DATA_DIR", ROOT / "data")) / "y_test_zero.csv")
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("GG_OUT_DIR", ROOT / "outputs")) / "gg_raw_all.csv")
    args = ap.parse_args()
    sub = build(args.test, args.template)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"{len(sub)} rows -> {args.out}")
    print(sub.describe().T[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
