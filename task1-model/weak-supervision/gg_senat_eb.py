# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Leak-free unsupervised valence / arousal for the French Senate (empirical Bayes).

Supersedes gg_unsup_score.py, whose validation leaked (see the experiment sheet): its prior used
features computed on the speech's own words (glove, style), so the prior partly reproduced the
measurement noise, and its self-check fed the prior full-text features of the degraded speeches.

Model
    obs_i  = nrc_<d>_mean of speech i      = true_i + e_i,   Var(e_i) = s2 / n_i  (n_i lexicon hits)
    prior  = f(context) where the context never uses speech i's own words:
             leave-one-out mean of the OTHER speeches of the same sitting day and ISO week,
             their volume, calendar features, log n_i (length only, not content)
    post_i = (obs_i / noise_i + prior_i / tau2) / (1 / noise_i + 1 / tau2)
    s2 and tau2 are fitted on the fit split by regressing the residual variance on 1/n
    (cross-fitted prior, grouped by day), so the noise model is learned, not assumed.

Leakage controls
    - fit / validation split FIRST, grouped by sitting day (GroupShuffleSplit, seed 42);
    - every learned quantity (prior model, s2, tau2, recalibration mean / sd) uses fit rows only;
    - no early stopping on validation rows, fixed hyper-parameters;
    - duplicates and placeholders are excluded from fitting and from validation;
    - context features only use input features (nrc means of other speeches), never a label.

Validation without labels, on real speeches of every length
    For an estimator q = c * obs + (terms independent of e), with mean-zero e of known variance:
        Cov(q, true)   = Cov(q, obs) - E[c * noise]
        Var(true)      = Var(obs) - E[noise]
        MSE(q, true)   = E[(q - obs)^2] + E[(2c - 1) * noise]
    hence Lin's CCC against the latent true level is estimated without simulation.

Usage:
    python scripts/gg_prep_features.py && python scripts/gg_clean_text.py   # once
    python scripts/gg_senat_eb.py
"""
from __future__ import annotations

import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.runlog import run_dir, save_config, save_metrics  # noqa: E402

DATA = Path(os.environ.get("GG_DATA_DIR", ROOT / "data"))
SOURCE = "senat"
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
SEED = 42
VAL_FRACTION = 0.3
CONTEXT_WEIGHT_CAP = 50  # cap on the weight of one speech in the day / week context means
N_BINS = 20              # bins of n for the residual-variance regression
SPLIT_KEY = "week"  # split / CV groups must contain every context window (day is inside week)
GBR = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
           l2_regularization=1.0, early_stopping=False, random_state=SEED)
MEAS_COLS = ["id", "date", "source", "nrc_hit_count_log",
             "nrc_V_mean", "nrc_A_mean", "nrc_V_std", "nrc_A_std"]


# ---------------------------------------------------------------- data
def load() -> pd.DataFrame:
    """Senate rows of train and test, measurement columns + text flags, one frame."""
    parts = []
    for name in ("train", "test"):
        df = pd.read_parquet(DATA / f"{name}.parquet", columns=MEAS_COLS)
        df = df[df["source"] == SOURCE]
        flags = pd.read_parquet(DATA / f"{name}_textflags.parquet")
        df = df.merge(flags, on="id", how="left", validate="1:1")
        df["split"] = name
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["n"] = np.expm1(df["nrc_hit_count_log"].astype("float64")).round()
    dt = pd.to_datetime(df["date"], errors="coerce")
    df["day"] = dt.dt.strftime("%Y-%m-%d").fillna("nodate_" + df["id"].astype(str))
    iso = dt.dt.isocalendar()
    df["week"] = (iso["year"].astype("string") + "-" + iso["week"].astype("string")).fillna(df["day"])
    df["year"] = dt.dt.year.astype("float64")
    df["month"] = dt.dt.month.astype("float64")
    df["weekday"] = dt.dt.weekday.astype("float64")
    return df


def loo_context(df: pd.DataFrame, d: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out weighted mean of nrc_<d>_mean over the OTHER speeches sharing `key`.

    Uses every Senate row with a measurement (train and test inputs, never a label),
    except placeholders. A speech never contributes to its own context.
    """
    obs = df[f"nrc_{d}_mean"].to_numpy("float64")
    w = np.where((df["n"] > 0) & ~df["is_placeholder"], np.minimum(df["n"], CONTEXT_WEIGHT_CAP), 0.0)
    g = df[key].to_numpy()
    sw = pd.Series(w).groupby(g).transform("sum").to_numpy()
    swx = pd.Series(w * obs).groupby(g).transform("sum").to_numpy()
    w_other = sw - w
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_other = np.where(w_other > 0, (swx - w * obs) / w_other, np.nan)
    return mean_other, w_other


def context_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for d in TARGETS:
        for key in ("day", "week"):
            m, w = loo_context(df, d, key)
            X[f"ctx_{key}_{d}"] = m
            if d == "V":
                X[f"ctx_{key}_weight"] = np.log1p(w)
    X["log_n"] = np.log1p(df["n"].to_numpy())
    for c in ("year", "month", "weekday"):
        X[c] = df[c].to_numpy()
    return X


# ---------------------------------------------------------------- model pieces
def prior_model(X, y, w) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**GBR).fit(X, y, sample_weight=w)


def crossfit_prior(X, y, w, groups, folds: int = 3) -> np.ndarray:
    """Out-of-fold prior on the fit rows, folds grouped by sitting day."""
    pred = np.empty(len(y))
    for a, b in GroupKFold(folds).split(X, y, groups):
        pred[b] = prior_model(X.iloc[a], y[a], w[a]).predict(X.iloc[b])
    return pred


def noise_model(resid: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Fit Var(obs - prior | n) = tau2 + s2 / n on binned residuals (weighted least squares).

    Valid because the prior does not use the speech's own words: its error is independent of e.
    """
    bins = pd.qcut(n, N_BINS, duplicates="drop")
    g = pd.DataFrame({"r2": resid ** 2, "inv_n": 1.0 / n, "bin": bins}).groupby("bin", observed=True)
    v, x, cnt = g["r2"].mean().to_numpy(), g["inv_n"].mean().to_numpy(), g.size().to_numpy()
    # a bin variance estimate has sampling variance ~ 2 v^2 / cnt: weight bins by cnt / v^2,
    # otherwise the very noisy shortest-speech bins dominate and tau2 collapses to 0
    sw = np.sqrt(cnt) / v
    A = np.c_[np.ones_like(x), x] * sw[:, None]
    tau2, s2 = np.linalg.lstsq(A, v * sw, rcond=None)[0]
    return max(float(tau2), 1e-8), max(float(s2), 1e-8)


def posterior(obs, noise, prior, tau2):
    w = (1.0 / noise) / (1.0 / noise + 1.0 / tau2)  # weight on the measurement
    return w * obs + (1 - w) * prior, w


def recalibrate(q, mean: float, sd: float):
    return (q - q.mean()) / q.std() * sd + mean


# ---------------------------------------------------------------- label-free evaluation
def eval_vs_true(q, c, obs, noise) -> dict:
    """CCC / RMSE of estimator q against the latent true level (moment identities, see docstring).

    c: per-row coefficient of obs in q (1 raw, 0 prior, w posterior, scaled after recalibration).
    """
    cov_qt = np.cov(q, obs, bias=True)[0, 1] - np.mean(c * noise)
    var_t = np.var(obs) - np.mean(noise)
    mean_t = np.mean(obs)
    ccc = 2 * cov_qt / (np.var(q) + var_t + (np.mean(q) - mean_t) ** 2)
    mse = np.mean((q - obs) ** 2) + np.mean((2 * c - 1) * noise)
    return {"ccc": float(ccc), "rmse": float(np.sqrt(max(mse, 0))),
            "corr": float(cov_qt / np.sqrt(np.var(q) * var_t))}


# ---------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    df = load()
    X = context_features(df)
    is_tr = (df["split"] == "train").to_numpy()
    usable = is_tr & (df["n"] > 0).to_numpy() & ~df["is_placeholder"].to_numpy(bool) \
        & ~df["is_duplicate"].to_numpy(bool)

    # 1. split first, grouped by sitting day
    idx = np.flatnonzero(usable)
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
    a, b = next(gss.split(idx, groups=df[SPLIT_KEY].to_numpy()[idx]))
    fit, val = idx[a], idx[b]
    for key in ("day", "week"):  # no context window may span fit and val
        assert not set(df[key].iloc[fit]) & set(df[key].iloc[val]), f"{key} shared across split"
    full = idx  # all usable train rows, for the final refit

    save_config({"method": "leak-free empirical Bayes, context = leave-one-out day/week means",
                 "source": SOURCE, "seed": SEED, "val_fraction": VAL_FRACTION, "gbr": GBR,
                 "context_weight_cap": CONTEXT_WEIGHT_CAP, "features": list(X.columns),
                 "split": f"GroupShuffleSplit by {SPLIT_KEY}"})
    metrics: dict[str, float] = {"n_fit": len(fit), "n_val": len(val), "n_test": int((~is_tr).sum()),
                                 "n_days_fit": int(df["day"].iloc[fit].nunique()),
                                 "n_days_val": int(df["day"].iloc[val].nunique())}
    te = np.flatnonzero(~is_tr)
    sub = {k: pd.DataFrame({"id": df["id"].to_numpy()[te]}) for k in ("raw", "raw_ccc", "eb", "eb_ccc")}
    n_all = np.maximum(df["n"].to_numpy(), 1)
    has_obs = (df["n"] > 0).to_numpy()

    for d, target in TARGETS.items():
        obs = df[f"nrc_{d}_mean"].to_numpy("float64")
        groups = df[SPLIT_KEY].to_numpy()

        # 2. noise model + tau2 from fit rows only (cross-fitted prior)
        w0 = np.minimum(n_all[fit], CONTEXT_WEIGHT_CAP)
        oof = crossfit_prior(X.iloc[fit], obs[fit], w0, groups[fit])
        tau2, s2 = noise_model(obs[fit] - oof, n_all[fit])
        noise_all = np.where(has_obs, s2 / n_all, np.inf)
        mu_fit = float(np.mean(obs[fit]))
        sd_true_fit = float(np.sqrt(max(np.var(obs[fit]) - np.mean(noise_all[fit]), 1e-10)))

        # 3. prior fitted on fit rows (precision weights), evaluated on val rows
        w_fit = 1.0 / (noise_all[fit] + tau2)
        m_fit = prior_model(X.iloc[fit], obs[fit], w_fit)
        pri_val = m_fit.predict(X.iloc[val])
        post_val, wv = posterior(obs[val], noise_all[val], pri_val, tau2)
        nv = noise_all[val]
        post_cal = recalibrate(post_val, mu_fit, sd_true_fit)
        k = sd_true_fit / post_val.std()
        k_raw = sd_true_fit / obs[val].std()
        res = {
            "raw": eval_vs_true(obs[val], np.ones_like(nv), obs[val], nv),
            "raw_ccc": eval_vs_true(recalibrate(obs[val], mu_fit, sd_true_fit), k_raw * np.ones_like(nv),
                                    obs[val], nv),
            "prior": eval_vs_true(pri_val, np.zeros_like(nv), obs[val], nv),
            "eb": eval_vs_true(post_val, wv, obs[val], nv),
            "eb_ccc": eval_vs_true(post_cal, k * wv, obs[val], nv),
        }
        for est, r in res.items():
            for mname, v in r.items():
                metrics[f"{d}_val_{mname}_{est}"] = v
        short = n_all[val] <= 10
        for est, q, c in (("raw", obs[val], np.ones_like(nv)), ("eb", post_val, wv)):
            r = eval_vs_true(q[short], c[short], obs[val][short], nv[short])
            metrics[f"{d}_val_ccc_{est}_short_n_le_10"] = r["ccc"]
        metrics.update({f"{d}_tau2": tau2, f"{d}_s2": s2, f"{d}_mean_weight_on_obs_val": float(wv.mean()),
                        f"{d}_reliability_raw_val": float(1 - np.mean(nv) / np.var(obs[val]))})

        # 4. final refit on all usable train rows (same hyper-parameters), predict test
        oof_full = crossfit_prior(X.iloc[full], obs[full], np.minimum(n_all[full], CONTEXT_WEIGHT_CAP),
                                  groups[full])
        tau2_f, s2_f = noise_model(obs[full] - oof_full, n_all[full])
        noise_f = np.where(has_obs, s2_f / n_all, np.inf)
        m_full = prior_model(X.iloc[full], obs[full], 1.0 / (noise_f[full] + tau2_f))
        pri_te = m_full.predict(X.iloc[te])
        post_te, _ = posterior(np.where(has_obs[te], obs[te], 0.0), noise_f[te], pri_te, tau2_f)
        mu_f = float(np.mean(obs[full]))
        sd_f = float(np.sqrt(max(np.var(obs[full]) - np.mean(noise_f[full]), 1e-10)))
        sub["raw"][target] = obs[te]
        sub["raw_ccc"][target] = recalibrate(obs[te], mu_f, sd_f)
        sub["eb"][target] = post_te
        sub["eb_ccc"][target] = recalibrate(post_te, mu_f, sd_f)

    out = Path(os.environ.get("GG_OUT_DIR", ROOT / "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    for k, s in sub.items():
        s.to_csv(out / f"gg_senat_{k}.csv", index=False)
    metrics["runtime_s"] = time.time() - t0
    save_metrics(metrics)
    for k, v in metrics.items():
        print(f"{k:42s} {v:.4g}")
    print("run dir:", run_dir())


if __name__ == "__main__":
    main()
