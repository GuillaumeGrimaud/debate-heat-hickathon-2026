# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Parliament-agnostic valence / arousal model: must work for ANY parliament / country / language.

Labels (no y_train exists): y_V = nrc_V_mean, y_A = nrc_A_mean for speeches with >= 1 NRC word
(the emotion of the text itself), as in gg_senat_pseudolabel.py.

Inputs: only features that exist and mean the same thing for any parliament. Never the label
source (nrc_*, ctx_*), never `source` (unknown for a new parliament), never the year (periods
differ by parliament), never a language-specific TF-IDF. Two feature sets are compared:
    en      : computed on the English translation (glove_mean_*, en_*)
    en_src  : en + source-language style / rhetoric features (style, native_*)

Validation, without any leakage:
    1. leave-one-parliament-out (LOPO) on the 4 train parliaments: train on 3, evaluate on the
       unseen 4th (no row, text or label of the held-out parliament is used for anything);
    1b. leave-one-LANGUAGE-out (LOLO): train on English parliaments, evaluate on French ones and
       vice versa. LOPO cannot penalise language-specific features (the other chamber of the
       same language stays in training), so the feature set is CHOSEN on LOLO;
    2. external test on Italy (x_Italia.csv): another country and language, never used for
       training, calibration or choices; the final model trained on the 4 parliaments is applied
       once.
    Duplicates / placeholders are removed before anything; weights match the pooled test-length
    mix (computed from x_test inputs only).

CCC recalibration: per length bucket, mean / sd of predictions taken from the LOPO out-of-fold
predictions (each parliament predicted by a model that never saw it), applied to Italy and to the
test. The feature set used for the submission is chosen on LOLO CCC (not on Italy).

Outputs:
    outputs/gg_universal_test.csv   predictions for ALL test ids (any parliament)
    runs/<run>/metrics.json         LOPO and Italy CCC per feature set / model / length bucket

Usage:
    python scripts/gg_prep_features.py && python scripts/gg_clean_text.py   # once
    python scripts/gg_universal.py [--nrows 50000]
"""
from __future__ import annotations

import argparse
import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.runlog import run_dir, save_config, save_metrics  # noqa: E402

DATA = Path(os.environ.get("GG_DATA_DIR", ROOT / "data"))
SEED = 42
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
PARLIAMENTS = ["assemblee", "senat", "uk_commons", "us_congress"]
LANGUAGES = {"fr": ["assemblee", "senat"], "en": ["uk_commons", "us_congress"]}
LABEL_SOURCE = ("nrc_", "ctx_")
META = {"id", "date", "source", "text_key", "is_placeholder", "is_duplicate", "n_copies", "n"}
BUCKETS = [0, 3, 9, np.inf]
BUCKET_NAMES = ["1-3", "4-9", ">=10"]
GBR = dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
           l2_regularization=1.0, early_stopping=False, random_state=SEED)
RIDGE_ALPHA = 10.0


# ---------------------------------------------------------------- data
def add_n(df: pd.DataFrame) -> pd.DataFrame:
    df["n"] = np.expm1(df["nrc_hit_count_log"].astype("float64")).round()
    return df


def load_train() -> pd.DataFrame:
    tr = pd.read_parquet(DATA / "train.parquet")
    tr = tr.merge(pd.read_parquet(DATA / "train_textflags.parquet"), on="id", validate="1:1")
    tr = tr[~tr["is_placeholder"].astype(bool) & ~tr["is_duplicate"].astype(bool)]
    return add_n(tr.reset_index(drop=True))


def feature_sets(cols) -> dict[str, list[str]]:
    usable = [c for c in cols if c not in META and not c.startswith(LABEL_SOURCE)]
    en = [c for c in usable if c.startswith(("glove_", "en_"))]
    src = [c for c in usable if c not in en]
    sets = {"en": en, "en_src": en + src}
    for s in sets.values():
        assert not [c for c in s if c.startswith(LABEL_SOURCE) or c in META], "forbidden input"
    return sets


def bucket(n) -> np.ndarray:
    return np.asarray(pd.cut(np.asarray(n), BUCKETS, labels=BUCKET_NAMES).astype("string").fillna("0"))


def length_weights(n: np.ndarray, target_shares: pd.Series) -> np.ndarray:
    """Importance weights so that the length mix of these rows matches `target_shares`."""
    b = bucket(n)
    own = pd.Series(b[n >= 1]).value_counts(normalize=True)
    return pd.Series(b).map(target_shares / own).fillna(0.0).to_numpy()


# ---------------------------------------------------------------- metrics / calibration
def ccc(x, y, w=None) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mx, my = np.sum(w * x), np.sum(w * y)
    vx, vy = np.sum(w * (x - mx) ** 2), np.sum(w * (y - my) ** 2)
    return float(2 * np.sum(w * (x - mx) * (y - my)) / (vx + vy + (mx - my) ** 2))


def wstats(x, w):
    w = np.asarray(w, float) / np.sum(w)
    m = float(np.sum(w * x))
    return m, float(np.sqrt(np.sum(w * (x - m) ** 2)))


def calib_fit(p, y, w, b) -> dict:
    params = {"global": (*wstats(p, w), *wstats(y, w))}
    for bn in BUCKET_NAMES:
        m = b == bn
        if m.sum() >= 50:
            params[bn] = (*wstats(p[m], w[m]), *wstats(y[m], w[m]))
    return params


def calib_apply(p, b, params) -> np.ndarray:
    def affine(x, prm):
        mp, sp, my, sy = prm
        return my + (x - mp) * (sy / sp)
    out = affine(p, params["global"])
    for bn in BUCKET_NAMES:
        m = b == bn
        if bn in params and m.any():
            out[m] = affine(p[m], params[bn])
    return out


# ---------------------------------------------------------------- model
class DenseModel:
    """HistGBR + Ridge (standardised) on parliament-agnostic dense features, averaged."""

    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, df, y, w):
        X = df[self.cols].to_numpy("float32")
        self.scaler = StandardScaler().fit(X)
        self.ridge = Ridge(alpha=RIDGE_ALPHA).fit(self.scaler.transform(X), y, sample_weight=w)
        self.gbr = HistGradientBoostingRegressor(**GBR).fit(X, y, sample_weight=w)
        return self

    def predict(self, df) -> dict[str, np.ndarray]:
        X = df[self.cols].to_numpy("float32")
        r, g = self.ridge.predict(self.scaler.transform(X)), self.gbr.predict(X)
        return {"ridge": r, "gbr": g, "avg": (r + g) / 2}


def report(metrics, prefix, preds: dict, y, w, b):
    for name, p in preds.items():
        metrics[f"{prefix}_wccc_{name}"] = ccc(p, y, w)
        for bn in BUCKET_NAMES:
            m = b == bn
            if m.sum() > 1:
                metrics[f"{prefix}_ccc_{name}_{bn}"] = ccc(p[m], y[m])


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrows", type=int, default=None, help="rows per parliament (quick run)")
    ap.add_argument("--cap", type=int, default=80_000,
                    help="max training rows per parliament for validation models (speed)")
    args = ap.parse_args()
    t0 = time.time()

    tr = load_train()
    te = add_n(pd.read_parquet(DATA / "test.parquet"))
    it = add_n(pd.read_parquet(DATA / "italia.parquet"))
    if args.nrows:
        tr = tr.groupby("source", group_keys=False).apply(
            lambda g: g.sample(min(args.nrows, len(g)), random_state=SEED)).reset_index(drop=True)
        it = it.sample(min(args.nrows, len(it)), random_state=SEED).reset_index(drop=True)
    sets = feature_sets([c for c in tr.columns if c in it.columns])  # must exist for Italy too
    shares = pd.Series(bucket(te.loc[te["n"] >= 1, "n"])).value_counts(normalize=True)

    lab_tr = (tr["n"] >= 1).to_numpy()
    tr = tr[lab_tr].reset_index(drop=True)
    it = it[it["n"] >= 1].reset_index(drop=True)
    b_tr, b_it = bucket(tr["n"]), bucket(it["n"])
    save_config({"seed": SEED, "gbr": GBR, "ridge_alpha": RIDGE_ALPHA, "nrows": args.nrows,
                 "feature_sets": {k: len(v) for k, v in sets.items()},
                 "validation": "LOPO + leave-one-language-out (selection) + external Italy", "cap": args.cap,
                 "labels": "nrc_<d>_mean, n >= 1", "weights": "length buckets matched to pooled test"})
    metrics: dict[str, float] = {"n_train_rows": len(tr), "n_italy_rows": len(it)}
    sub = pd.DataFrame({"id": te["id"].to_numpy()})
    b_te = bucket(te["n"])

    for d, target in TARGETS.items():
        y = tr[f"nrc_{d}_mean"].to_numpy(float)
        y_it = it[f"nrc_{d}_mean"].to_numpy(float)
        best = (None, -np.inf)
        rng = np.random.default_rng(SEED)
        # random cap of training rows per parliament for validation models (speed only)
        capped = np.zeros(len(tr), dtype=bool)
        for p in PARLIAMENTS:
            idx = np.flatnonzero((tr["source"] == p).to_numpy())
            capped[rng.choice(idx, min(args.cap, len(idx)), replace=False)] = True
        for fs, cols in sets.items():
            # 1b. LOLO: train on one language, evaluate on the other (selection criterion)
            lolo = []
            for lang, parls in LANGUAGES.items():
                hold = tr["source"].isin(parls).to_numpy()
                fit_m = ~hold & capped
                m = DenseModel(cols).fit(tr[fit_m], y[fit_m], length_weights(tr.loc[fit_m, "n"].to_numpy(), shares))
                preds = m.predict(tr[hold])
                w_h = length_weights(tr.loc[hold, "n"].to_numpy(), shares)
                report(metrics, f"{d}_{fs}_lolo_{lang}", preds, y[hold], w_h, b_tr[hold])
                lolo.append(metrics[f"{d}_{fs}_lolo_{lang}_wccc_avg"])
                print(f"[{d}/{fs}] LOLO held-out {lang}: wCCC avg {lolo[-1]:.3f}", flush=True)
            lolo_mean = float(np.mean(lolo))
            metrics[f"{d}_{fs}_lolo_mean_wccc_avg"] = lolo_mean
            # 1. LOPO: each parliament predicted by a model trained on the 3 others only
            oof = np.empty(len(tr))
            for p in PARLIAMENTS:
                hold = (tr["source"] == p).to_numpy()
                fit_m = ~hold & capped
                w_fit = length_weights(tr.loc[fit_m, "n"].to_numpy(), shares)
                m = DenseModel(cols).fit(tr[fit_m], y[fit_m], w_fit)
                preds = m.predict(tr[hold])
                oof[hold] = preds["avg"]
                w_h = length_weights(tr.loc[hold, "n"].to_numpy(), shares)
                report(metrics, f"{d}_{fs}_lopo_{p}", preds, y[hold], w_h, b_tr[hold])
                print(f"[{d}/{fs}] LOPO {p}: wCCC avg {metrics[f'{d}_{fs}_lopo_{p}_wccc_avg']:.3f}",
                      flush=True)
            w_all = length_weights(tr["n"].to_numpy(), shares)
            lopo_mean = float(np.mean([metrics[f"{d}_{fs}_lopo_{p}_wccc_avg"] for p in PARLIAMENTS]))
            metrics[f"{d}_{fs}_lopo_mean_wccc_avg"] = lopo_mean
            # calibration from LOPO out-of-fold predictions (no Italy, no test)
            params = calib_fit(oof, y, w_all, b_tr)
            lopo_cal = float(np.mean([ccc(calib_apply(oof[(tr["source"] == p).to_numpy()].copy(),
                                                      b_tr[(tr["source"] == p).to_numpy()], params),
                                          y[(tr["source"] == p).to_numpy()],
                                          w_all[(tr["source"] == p).to_numpy()]) for p in PARLIAMENTS]))
            metrics[f"{d}_{fs}_lopo_mean_wccc_avg_calibrated_insample_params"] = lopo_cal

            # 2. final model on the 4 parliaments, applied once to Italy
            final = DenseModel(cols).fit(tr, y, w_all)
            p_it = final.predict(it)
            w_it = length_weights(it["n"].to_numpy(), shares)
            p_it["avg_calibrated"] = calib_apply(p_it["avg"].copy(), b_it, params)
            report(metrics, f"{d}_{fs}_italy", p_it, y_it, w_it, b_it)
            print(f"[{d}/{fs}] LOPO mean {lopo_mean:.3f} | Italy avg {metrics[f'{d}_{fs}_italy_wccc_avg']:.3f}"
                  f" calibrated {metrics[f'{d}_{fs}_italy_wccc_avg_calibrated']:.3f}", flush=True)

            # choice of feature set on LOLO only (never on Italy)
            if lolo_mean > best[1]:
                best = (fs, lolo_mean)
                p_te = calib_apply(final.predict(te)["avg"].copy(), b_te, params)
                sub[target] = p_te
        metrics[f"{d}_chosen_set_is_en_src"] = float(best[0] == "en_src")
        print(f"[{d}] chosen feature set (on LOLO): {best[0]}", flush=True)

    out = Path(os.environ.get("GG_OUT_DIR", ROOT / "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out / f"gg_universal_test{'_nrows' if args.nrows else ''}.csv", index=False)
    metrics["runtime_s"] = time.time() - t0
    save_metrics(metrics)
    print("run dir:", run_dir(), "| runtime", round(metrics["runtime_s"]), "s")


if __name__ == "__main__":
    main()
