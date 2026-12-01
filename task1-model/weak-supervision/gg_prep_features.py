# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Convert the provided CSVs to compact parquet files (numeric features + id/date/source, no text).

The raw CSVs are large (up to 1.9 GB, mostly the `clean_text` column) and slow to parse.
This script reads them in chunks, drops the text, casts numeric columns to float32 and writes
data/<name>.parquet. Files stay in data/ (git-ignored, never committed).

Usage:
    python scripts/gg_prep_features.py                # train + test + italia
    python scripts/gg_prep_features.py --only test
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(os.environ.get("GG_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
FILES = {
    "train": "x_train_final.csv",
    "test": "x_test_final.csv",
    "italia": "x_Italia.csv",
}
META = ["id", "date", "source"]
TEXT = "clean_text"


def convert(name: str, chunksize: int = 100_000) -> Path:
    """Stream one CSV into data/<name>.parquet without the text column."""
    src = DATA / FILES[name]
    out = DATA / f"{name}.parquet"
    cols = pd.read_csv(src, nrows=0).columns
    usecols = [c for c in cols if c != TEXT]
    writer = None
    n = 0
    for chunk in pd.read_csv(src, usecols=usecols, chunksize=chunksize, low_memory=False):
        for c in chunk.columns:
            if c in ("date", "source"):
                chunk[c] = chunk[c].astype("string")
            elif c == "id":
                chunk[c] = chunk[c].astype("int64")
            else:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out, table.schema)
        writer.write_table(table)
        n += len(chunk)
    if writer is not None:
        writer.close()
    print(f"{name}: {n} rows, {len(usecols)} columns -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(FILES), nargs="*")
    args = ap.parse_args()
    for name in args.only or FILES:
        convert(name)


if __name__ == "__main__":
    main()
