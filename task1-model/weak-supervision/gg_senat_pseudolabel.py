# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""French Senate: build our own valence / arousal labels, then train a leak-free text model.

There is no y_train: labels are created from the provided lexicon measures, then a model is
trained to predict them from what it can read in the text WITHOUT the lexicon.

1. Labels (per speech, from its own provided columns only)
       y_V = nrc_V_mean, y_A = nrc_A_mean for every speech with n >= 1 lexicon word (n = 0 has
       a 0.5 fallback, no information). Short speeches are KEPT: the target is the emotion of the
       text itself, so "Bien dit !" is an exact label, not a noisy one (v1 dropped n < 10, i.e.
       51 % of the Senate test). Weights: length-bucket importance weights so that the share of
       1-3 / 4-9 / >= 10 lexicon-word speeches matches the test inputs (covariate-shift
       correction from x_test's n only, never a label).
2. Inputs (never derived from the lexicon used for labels)
       - our own word TF-IDF on `clean_text` (1-2 grams), fitted on the FIT split only;
       - provided glove_mean_* and style / rhetoric features (style, native_*, en_*).
       Every nrc_* / ctx_* column is excluded (asserted): they are the label source.
3. Leakage controls
       - Senate only; exact duplicates and placeholders removed BEFORE the split: every text is
         on one side only, as between train and test (only 0.1 % of Senate test texts exist in
         train);
       - split first, grouped by ISO week of the sitting (no week shared, asserted);
       - every fitted object (TF-IDF, scaler, noise model, models) sees FIT rows only;
       - fixed hyper-parameters, no tuning on validation; validation used once for reporting;
       - final models refitted on all train rows with the same settings to predict the test.
4. CCC recalibration (leak-free)
       Predictions are under-dispersed, which CCC penalises. For a fixed correlation, the
       CCC-optimal affine map matches the prediction mean / sd to the label mean / sd (CCC then
       equals the correlation). Mean / sd of predictions are taken from OUT-OF-FOLD predictions
       on the fit split (3-fold GroupKFold by week), never from in-sample predictions nor from
       validation. Two variants, global or per length bucket; the variant is chosen on the
       fit-split out-of-fold CCC, then reported once on validation. The test predictions of the
       model refitted on all train rows are calibrated with these fit-split parameters.
5. Report: Lin's CCC on validation labels (test-like weighting and per length bucket).

Usage:
    python scripts/gg_prep_features.py && python scripts/gg_clean_text.py   # once
    python scripts/gg_senat_pseudolabel.py [--nrows 10000]
"""
from __future__ import annotations

import argparse
import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.runlog import run_dir, save_config, save_metrics  # noqa: E402

DATA = Path(os.environ.get("GG_DATA_DIR", ROOT / "data"))
SOURCE = "senat"
SEED = 42
VAL_FRACTION = 0.3
MIN_HITS = 1
BUCKETS = [0, 3, 9, np.inf]  # lexicon-word count buckets: 1-3, 4-9, >= 10
BUCKET_NAMES = ["1-3", "4-9", ">=10"]
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
LABEL_SOURCE_PREFIXES = ("nrc_", "ctx_")
TFIDF = dict(ngram_range=(1, 2), min_df=5, max_df=0.5, max_features=200_000, sublinear_tf=True,
             strip_accents=None, lowercase=True)
RIDGE_ALPHA = 3.0
GBR = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=100,
           l2_regularization=1.0, early_stopping=False, random_state=SEED)


# ---------------------------------------------------------------- data
def load(name: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"{name}.parquet")
    df = df[df["source"] == SOURCE]
    df = df.merge(pd.read_parquet(DATA / f"{name}_senat_text.parquet"), on="id", validate="1:1")
    df = df.merge(pd.read_parquet(DATA / f"{name}_textflags.parquet"), on="id", validate="1:1")
    df["n"] = np.expm1(df["nrc_hit_count_log"].astype("float64")).round()
    dt = pd.to_datetime(df["date"], errors="coerce")
    iso = dt.dt.isocalendar()
    df["week"] = (iso["year"].astype("string") + "-" + iso["week"].astype("string")).fillna(
        "nodate_" + df["id"].astype(str))
    df["year"] = dt.dt.year.astype("float64")
    return df.reset_index(drop=True)


def dense_inputs(df: pd.DataFrame) -> list[str]:
    """Provided non-lexicon features: glove, style, native_*, en_*, year."""
    drop = {"id", "date", "source", "clean_text", "week", "n", "text_key", "is_placeholder",
            "is_duplicate", "n_copies"}
    cols = [c for c in df.columns if c not in drop and not c.startswith(LABEL_SOURCE_PREFIXES)]
    assert not [c for c in cols if c.startswith(LABEL_SOURCE_PREFIXES)], "label source in inputs"
    return cols


# ---------------------------------------------------------------- labels
def bucket(n: np.ndarray) -> np.ndarray:
    return np.asarray(pd.cut(n, BUCKETS, labels=BUCKET_NAMES).astype("string").fillna("0"))


def test_shares(te: pd.DataFrame) -> pd.Series:
    """Share of each length bucket among test speeches with n >= 1 (inputs only)."""
    b = bucket(te.loc[te["n"] >= MIN_HITS, "n"].to_numpy())
    return pd.Series(b).value_counts(normalize=True)


def make_labels(df: pd.DataFrame, d: str, shares: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label (row's own nrc mean), importance weight (test share / own share of its length
    bucket) and 'labelled' mask (n >= 1)."""
    y = df[f"nrc_{d}_mean"].to_numpy("float64")
    n = df["n"].to_numpy("float64")
    labelled = n >= MIN_HITS
    b = bucket(n)
    own = pd.Series(b[labelled]).value_counts(normalize=True)
    w = pd.Series(b).map(shares / own).fillna(0.0).to_numpy()
    return y, w, labelled


# ---------------------------------------------------------------- metrics
def ccc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    return float(2 * cov / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def wccc(x, y, w) -> float:
    """Weighted CCC (weights = label reliability)."""
    x, y, w = (np.asarray(a, float) for a in (x, y, w))
    w = w / w.sum()
    mx, my = np.sum(w * x), np.sum(w * y)
    vx, vy = np.sum(w * (x - mx) ** 2), np.sum(w * (y - my) ** 2)
    cov = np.sum(w * (x - mx) * (y - my))
    return float(2 * cov / (vx + vy + (mx - my) ** 2))


# ---------------------------------------------------------------- models
class TextModel:
    """Ridge on [word TF-IDF | scaled dense features] + HistGBR on dense features, averaged.

    Every transformer is fitted inside `fit`, so it only ever sees the rows passed to it.
    """

    def __init__(self, dense_cols: list[str]):
        self.dense_cols = dense_cols

    def fit(self, df: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "TextModel":
        self.tfidf = TfidfVectorizer(**TFIDF).fit(df["clean_text"])
        self.scaler = StandardScaler().fit(self._dense(df))
        self.ridge = Ridge(alpha=RIDGE_ALPHA).fit(self._sparse(df), y, sample_weight=w)
        self.gbr = HistGradientBoostingRegressor(**GBR).fit(self._dense(df), y, sample_weight=w)
        return self

    def _dense(self, df):
        return df[self.dense_cols].to_numpy("float32")

    def _sparse(self, df):
        return sparse.hstack([self.tfidf.transform(df["clean_text"]),
                              sparse.csr_matrix(self.scaler.transform(self._dense(df)))]).tocsr()

    def predict_parts(self, df) -> dict[str, np.ndarray]:
        r, g = self.ridge.predict(self._sparse(df)), self.gbr.predict(self._dense(df))
        return {"ridge": r, "gbr": g, "avg": (r + g) / 2}


# ---------------------------------------------------------------- CCC recalibration
def wstats(x, w) -> tuple[float, float]:
    w = np.asarray(w, float) / np.sum(w)
    m = float(np.sum(w * x))
    return m, float(np.sqrt(np.sum(w * (x - m) ** 2)))


def calib_fit(p, y, w, b) -> dict:
    """Mean / sd of predictions (out-of-fold) and labels, globally and per length bucket."""
    params = {"global": (*wstats(p, w), *wstats(y, w))}
    for bn in BUCKET_NAMES:
        m = b == bn
        if m.sum() >= 50:
            params[bn] = (*wstats(p[m], w[m]), *wstats(y[m], w[m]))
    return params


def calib_apply(p, b, params: dict, mode: str) -> np.ndarray:
    def affine(x, prm):
        mp, sp, my, sy = prm
        return my + (x - mp) * (sy / sp)
    if mode == "none":
        return p
    out = affine(p, params["global"])
    if mode == "bucket":
        for bn in BUCKET_NAMES:
            m = b == bn
            if bn in params and m.any():
                out[m] = affine(p[m], params[bn])
    return out


def oof_predictions(df, y, w, dense_cols, folds: int = 3) -> np.ndarray:
    """Out-of-fold 'avg' predictions on the fit split, folds grouped by week."""
    pred = np.empty(len(df))
    for k, (a, b) in enumerate(GroupKFold(folds).split(df, y, df["week"])):
        m = TextModel(dense_cols).fit(df.iloc[a], y[a], w[a])
        pred[b] = m.predict_parts(df.iloc[b])["avg"]
        print(f"    oof fold {k + 1}/{folds}", flush=True)
    return pred


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrows", type=int, default=None, help="subsample train/test (quick run)")
    args = ap.parse_args()
    t0 = time.time()
    tr, te = load("train"), load("test")
    if args.nrows:
        tr = tr.sample(min(args.nrows, len(tr)), random_state=SEED).reset_index(drop=True)
        te = te.head(args.nrows).reset_index(drop=True)
    dense_cols = dense_inputs(tr)

    # cleaning BEFORE the split
    usable = (~tr["is_placeholder"].astype(bool) & ~tr["is_duplicate"].astype(bool)).to_numpy()
    tr = tr[usable].reset_index(drop=True)

    # split first, grouped by week
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
    fit_i, val_i = next(gss.split(tr, groups=tr["week"]))
    fit, val = tr.iloc[fit_i].reset_index(drop=True), tr.iloc[val_i].reset_index(drop=True)
    assert not set(fit["week"]) & set(val["week"]), "week shared across split"

    save_config({"source": SOURCE, "seed": SEED, "val_fraction": VAL_FRACTION, "min_hits": MIN_HITS,
                 "label": "nrc_<d>_mean where n >= 1; length-bucket importance weights matching test inputs",
                 "split": "GroupShuffleSplit by ISO week", "tfidf": TFIDF, "ridge_alpha": RIDGE_ALPHA,
                 "gbr": GBR, "n_dense_inputs": len(dense_cols), "nrows": args.nrows})
    metrics: dict[str, float] = {"n_fit_rows": len(fit), "n_val_rows": len(val), "n_test": len(te)}
    sub = pd.DataFrame({"id": te["id"].to_numpy()})
    sub_raw = pd.DataFrame({"id": te["id"].to_numpy()})
    b_te = bucket(te["n"].to_numpy())

    shares = test_shares(te)
    metrics.update({f"test_share_{b}": float(shares.get(b, 0)) for b in BUCKET_NAMES})
    for d, target in TARGETS.items():
        y_f, w_f, lab_f = make_labels(fit, d, shares)
        y_v, w_v, lab_v = make_labels(val, d, shares)
        metrics.update({f"{d}_n_fit_labelled": int(lab_f.sum()), f"{d}_n_val_labelled": int(lab_v.sum())})

        model = TextModel(dense_cols).fit(fit[lab_f], y_f[lab_f], w_f[lab_f])
        parts = model.predict_parts(val[lab_v])
        b_v = bucket(val.loc[lab_v, "n"].to_numpy())
        for name, p in parts.items():
            # main figure: CCC with test-like length mix (importance-weighted)
            metrics[f"{d}_val_wccc_{name}"] = wccc(p, y_v[lab_v], w_v[lab_v])
            metrics[f"{d}_val_ccc_unweighted_{name}"] = ccc(p, y_v[lab_v])
            for bn in BUCKET_NAMES:
                m = b_v == bn
                metrics[f"{d}_val_ccc_{name}_{bn}"] = ccc(p[m], y_v[lab_v][m])
        # reference: constant = fit label mean (CCC 0) is implicit; report label spread
        metrics[f"{d}_val_label_sd"] = float(y_v[lab_v].std())
        metrics[f"{d}_val_pred_sd_avg"] = float(parts["avg"].std())

        # CCC recalibration: parameters + variant choice from fit-split out-of-fold predictions
        fl = fit[lab_f].reset_index(drop=True)
        yl, wl = y_f[lab_f], w_f[lab_f]
        b_f = bucket(fl["n"].to_numpy())
        oof = oof_predictions(fl, yl, wl, dense_cols)
        params = calib_fit(oof, yl, wl, b_f)
        oof_scores = {mode: wccc(calib_apply(oof.copy(), b_f, params, mode), yl, wl)
                      for mode in ("none", "global", "bucket")}
        chosen = max(oof_scores, key=oof_scores.get)
        metrics.update({f"{d}_oof_wccc_{m}": v for m, v in oof_scores.items()})
        metrics[f"{d}_calib_chosen_bucket"] = float(chosen == "bucket")
        metrics[f"{d}_calib_chosen_global"] = float(chosen == "global")
        # one-shot report on validation, all variants (choice already fixed above)
        for mode in ("none", "global", "bucket"):
            pc = calib_apply(parts["avg"].copy(), b_v, params, mode)
            metrics[f"{d}_val_wccc_cal_{mode}"] = wccc(pc, y_v[lab_v], w_v[lab_v])
            for bn in BUCKET_NAMES:
                m = b_v == bn
                metrics[f"{d}_val_ccc_cal_{mode}_{bn}"] = ccc(pc[m], y_v[lab_v][m])
        metrics[f"{d}_val_pred_sd_cal_{chosen}"] = float(
            calib_apply(parts["avg"].copy(), b_v, params, chosen).std())

        # final: refit on all cleaned train rows, same settings, predict test, same calibration
        y_a, w_a, lab_a = make_labels(tr, d, shares)
        final = TextModel(dense_cols).fit(tr[lab_a], y_a[lab_a], w_a[lab_a])
        p_te = final.predict_parts(te)["avg"]
        sub_raw[target] = p_te
        sub[target] = calib_apply(p_te.copy(), b_te, params, chosen)
        print(f"[{d}] done", flush=True)

    out = Path(os.environ.get("GG_OUT_DIR", ROOT / "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    tag = "_nrows" if args.nrows else ""
    sub_raw.to_csv(out / f"gg_senat_textmodel_uncal{tag}.csv", index=False)
    sub.to_csv(out / f"gg_senat_textmodel{tag}.csv", index=False)
    metrics["runtime_s"] = time.time() - t0
    save_metrics(metrics)
    for k_, v in metrics.items():
        print(f"{k_:32s} {v:.4g}")
    print("run dir:", run_dir())


if __name__ == "__main__":
    main()
