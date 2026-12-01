# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""DEPRECATED (validation leak, see docs/experiments/2026-11-27_gg_score-non-supervise.md): use gg_senat_eb.py.

Unsupervised valence / arousal scores from the provided features (no labels, no pretrained model).

Idea: the provided lexicon mean `nrc_<d>_mean` (d = V or A) is a *noisy measurement* of a speech's
emotional level: it averages the scores of the n lexicon words found in the text, so its sampling
noise is roughly s2 / n (s2 = within-speech variance of word scores). Short speeches are noisy.
We combine it with a *prior* predicted from context (source, year, style and the provided GloVe
mean features, but no lexicon / ctx feature) using precision weighting (empirical Bayes):

    posterior = (obs / noise + prior / tau2) / (1 / noise + 1 / tau2)

tau2 = variance of the true level around the prior, estimated out-of-fold as
var(obs - prior) - mean(noise).

Three candidate predictions are written for the test set:
    s1_raw      : nrc means as-is (baseline)
    s2_source   : shrinkage toward the per-source mean (prior = source mean)
    s3_context  : shrinkage toward the context-model prior (main method)

Self-check without labels: on long speeches (n >= LONG_N, obs is reliable) we simulate a short
speech by adding noise of variance s2 / m, then measure how well each estimator recovers obs.

Usage:
    python scripts/gg_prep_features.py          # once, builds data/*.parquet
    python scripts/gg_unsup_score.py [--nrows 10000] [--no-glove]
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.runlog import run_dir, save_config, save_metrics  # noqa: E402

DATA = Path(os.environ.get("GG_DATA_DIR", ROOT / "data"))
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
SEED = 42
LONG_N = 100        # speeches with at least this many lexicon hits are treated as "reliable"
SIM_M = (5, 10, 25)  # simulated numbers of hits for the self-check


# ---------------------------------------------------------------- data
def load(nrows: int | None, reduced: bool, source: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test parquet files (gg_prep_features.py, or gg_feature_links.py if reduced)."""
    suffix = "_reduced" if reduced else ""
    tr = pd.read_parquet(DATA / f"train{suffix}.parquet")
    te = pd.read_parquet(DATA / f"test{suffix}.parquet")
    flags = DATA / "train_textflags.parquet"
    if flags.exists():  # built by gg_clean_text.py
        tr = tr.merge(pd.read_parquet(flags), on="id", how="left", validate="1:1")
    else:
        print("WARNING: no text flags, run scripts/gg_clean_text.py for cleaning", flush=True)
        tr["is_placeholder"], tr["is_duplicate"], tr["text_key"] = False, False, tr["id"]
    if source:  # restrict the whole study to one parliament (train and test)
        tr, te = tr[tr["source"] == source], te[te["source"] == source]
    if nrows:
        tr = tr.sample(min(nrows, len(tr)), random_state=SEED)
        te = te.head(nrows)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def context_features(df: pd.DataFrame, use_glove: bool) -> pd.DataFrame:
    """Non-lexicon features for the prior: drops every nrc_* / ctx_* column (they carry the measure)."""
    drop = [c for c in df.columns if c.startswith(("nrc_", "ctx_"))] + ["id", "date", "source"]
    drop += [c for c in ("text_key", "is_placeholder", "is_duplicate", "n_copies") if c in df.columns]
    if not use_glove:
        drop += [c for c in df.columns if c.startswith("glove_")]
    X = df.drop(columns=drop)
    X["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.astype("float32")
    for s in ("assemblee", "senat", "uk_commons", "us_congress"):
        X[f"src_{s}"] = (df["source"] == s).astype("float32")
    return X


def measurement(df: pd.DataFrame, d: str, s2_by_source: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Observed lexicon mean and its sampling noise variance (inf when no lexicon word was found)."""
    n = np.expm1(df["nrc_hit_count_log"].to_numpy(dtype="float64")).round()
    obs = df[f"nrc_{d}_mean"].to_numpy(dtype="float64")
    s2 = df["source"].map(s2_by_source).to_numpy(dtype="float64")
    noise = np.where(n > 0, s2 / np.maximum(n, 1), np.inf)
    return obs, noise


def pooled_within_var(df: pd.DataFrame, d: str) -> pd.Series:
    """Pooled within-speech variance of word scores, per source (stable, unlike per-speech std)."""
    n = np.expm1(df["nrc_hit_count_log"]).round()
    ok = n >= 5
    w = (n[ok] - 1)
    ss = (df.loc[ok, f"nrc_{d}_std"].astype("float64") ** 2) * n[ok]  # std is assumed population std
    g = df.loc[ok, "source"]
    return ss.groupby(g).sum() / w.groupby(g).sum()


# ---------------------------------------------------------------- estimators
def combine(obs, noise, prior, tau2):
    """Precision-weighted average of measurement and prior."""
    w_obs = np.where(np.isfinite(noise), 1.0 / noise, 0.0)
    w_pri = 1.0 / tau2
    obs0 = np.where(np.isfinite(noise), obs, 0.0)
    return (w_obs * obs0 + w_pri * prior) / (w_obs + w_pri)


def fit_prior_model(X, y, w) -> HistGradientBoostingRegressor:
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, max_leaf_nodes=63,
                                      min_samples_leaf=100, l2_regularization=1.0,
                                      early_stopping=True, validation_fraction=0.1,
                                      n_iter_no_change=20, random_state=SEED)
    m.fit(X, y, sample_weight=w)
    return m


def split_fit_eval(usable: np.ndarray, keys: np.ndarray, max_fit: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Random fit rows (<= max_fit) and held-out eval rows, both among cleaned rows.

    Eval rows never share a text with a fit row, so copies of a speech cannot leak.
    """
    cand = np.flatnonzero(usable)
    n_fit = min(max_fit, int(0.7 * len(cand)))
    fit = np.sort(rng.choice(cand, n_fit, replace=False))
    is_eval = usable.copy()
    is_eval[fit] = False
    is_eval &= ~np.isin(keys, keys[fit])
    return fit, np.flatnonzero(is_eval)


def fit_prior(X, obs, noise, fit_idx) -> HistGradientBoostingRegressor:
    """Context prior fitted once; rows weighted by measurement reliability."""
    w = 1.0 / (noise[fit_idx] + np.median(noise[fit_idx]))
    return fit_prior_model(X.iloc[fit_idx], obs[fit_idx], w)


def estimate_tau2(obs, noise, prior, s2) -> float:
    """Variance of the true level around the prior, measured on long speeches only.

    On short speeches the prior can partly reproduce the measurement noise (e.g. glove means
    of a 2-word speech encode those very words), which would make var(obs - prior) - noise
    collapse to 0. On long speeches the noise is negligible, so the residual is ~ prior error.
    """
    long_ = np.isfinite(noise) & (noise <= s2 / LONG_N)
    return max(np.var(obs[long_] - prior[long_]) - np.mean(noise[long_]), 1e-6)


def self_check(obs, noise, s2, priors: dict[str, tuple[np.ndarray, float]], rng) -> dict:
    """Simulate short speeches from long ones; RMSE of each estimator vs the long-speech value."""
    out = {}
    long_ = np.isfinite(noise) & (noise <= s2 / LONG_N)
    truth = obs[long_]
    for m in SIM_M:
        sim_noise = s2[long_] / m
        sim_obs = truth + rng.normal(0, np.sqrt(sim_noise))
        out[f"selfcheck_m{m}_rmse_raw"] = float(np.sqrt(np.mean((sim_obs - truth) ** 2)))
        for name, (prior, tau2) in priors.items():
            est = combine(sim_obs, sim_noise, prior[long_], tau2)
            out[f"selfcheck_m{m}_rmse_{name}"] = float(np.sqrt(np.mean((est - truth) ** 2)))
    out["selfcheck_n_long"] = int(long_.sum())
    return out


def ccc(x, y) -> float:
    """Lin's concordance correlation coefficient (official leaderboard metric)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    return float(2 * cov / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def recalibrate(est, mean: float, sd: float):
    """Keep the ranking of `est`, impose a target mean and standard deviation.

    For a fixed correlation, CCC is maximal when prediction mean / sd match the target's,
    whereas shrinkage estimators are under-dispersed.
    """
    est = np.asarray(est, float)
    return (est - est.mean()) / est.std() * sd + mean


def self_check_ccc(obs, noise, s2, n_pool, priors, mean, sd_true, sd_obs, rng) -> dict:
    """Realistic self-check for CCC: long speeches degraded to a length drawn from the real
    distribution of lexicon hits, then CCC of each estimator vs the long-speech value."""
    long_ = np.isfinite(noise) & (noise <= s2 / LONG_N)
    truth = obs[long_]
    m = rng.choice(n_pool, size=long_.sum())
    sim_noise = s2[long_] / m
    sim_obs = truth + rng.normal(0, np.sqrt(sim_noise))
    out = {"ccc_real_raw": ccc(sim_obs, truth)}
    for name, (prior, tau2) in priors.items():
        est = combine(sim_obs, sim_noise, prior[long_], tau2)
        out[f"ccc_real_{name}"] = ccc(est, truth)
        out[f"ccc_real_{name}_match_true"] = ccc(recalibrate(est, mean, sd_true), truth)
        out[f"ccc_real_{name}_match_obs"] = ccc(recalibrate(est, mean, sd_obs), truth)
    out["ccc_real_corr_context"] = float(np.corrcoef(combine(sim_obs, sim_noise, priors["context"][0][long_],
                                                             priors["context"][1]), truth)[0, 1])
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrows", type=int, default=None, help="subsample for a quick run")
    ap.add_argument("--no-glove", action="store_true", help="exclude provided glove_mean_* features")
    ap.add_argument("--all-features", action="store_true", help="use all features, not the reduced set")
    ap.add_argument("--tag", default="", help="suffix for submission file names")
    ap.add_argument("--prior-rows", type=int, default=150_000, help="max rows to fit the prior")
    ap.add_argument("--source", choices=["assemblee", "senat", "uk_commons", "us_congress"],
                    default=None, help="restrict train and test to one parliament")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    tr, te = load(args.nrows, reduced=not args.all_features, source=args.source)
    print(f"train {len(tr)} rows, test {len(te)} rows (source={args.source or 'all'})", flush=True)
    Xtr, Xte = context_features(tr, not args.no_glove), context_features(te, not args.no_glove)
    save_config({"method": "empirical-bayes shrinkage of nrc means", "prior_model": "HistGBR",
                 "use_glove": not args.no_glove, "reduced": not args.all_features, "nrows": args.nrows, "long_n": LONG_N,
                 "sim_m": list(SIM_M), "seed": SEED, "prior_rows": args.prior_rows, "source": args.source, "n_context_features": Xtr.shape[1]})

    metrics: dict[str, float] = {}
    subs = {k: pd.DataFrame({"id": te["id"]})
            for k in ("s1_raw", "s2_source", "s3_context", "s4_ccc_true", "s5_ccc_obs")}
    for d, target in TARGETS.items():
        print(f"[{d}] measurement + priors", flush=True)
        s2_src = pooled_within_var(tr, d)
        obs_tr, noise_tr = measurement(tr, d, s2_src)
        obs_te, noise_te = measurement(te, d, s2_src)
        ok = np.isfinite(noise_tr)
        s2_row = tr["source"].map(s2_src).to_numpy()

        # s2: prior = per-source mean
        clean = ok & ~tr["is_placeholder"].to_numpy(bool) & ~tr["is_duplicate"].to_numpy(bool)
        src_mean = pd.Series(obs_tr[clean]).groupby(tr.loc[clean, "source"].to_numpy()).mean()
        pri_src_tr = tr["source"].map(src_mean).to_numpy()
        pri_src_te = te["source"].map(src_mean).to_numpy()
        tau2_src = estimate_tau2(obs_tr[clean], noise_tr[clean], pri_src_tr[clean], s2_row[clean])

        # s3: prior = context model, fitted once on a subset; tau2 / self-check on held-out rows
        fit_idx, ev = split_fit_eval(clean, tr["text_key"].to_numpy(), args.prior_rows, rng)
        metrics[f"{d}_n_clean_rows"] = int(clean.sum())
        model = fit_prior(Xtr, obs_tr, noise_tr, fit_idx)
        pri_ctx_ev = model.predict(Xtr.iloc[ev])
        pri_ctx_te = model.predict(Xte)
        tau2_ctx = estimate_tau2(obs_tr[ev], noise_tr[ev], pri_ctx_ev, s2_row[ev])
        print(f"    prior fitted on {len(fit_idx)} rows, {model.n_iter_} iterations", flush=True)

        subs["s1_raw"][target] = obs_te
        subs["s2_source"][target] = combine(obs_te, noise_te, pri_src_te, tau2_src)
        subs["s3_context"][target] = combine(obs_te, noise_te, pri_ctx_te, tau2_ctx)
        # CCC-oriented variants: same ranking as s3, recalibrated mean / spread
        mu = float(np.mean(obs_tr[clean]))
        sd_obs = float(np.std(obs_tr[clean]))
        sd_true = float(np.sqrt(max(np.var(obs_tr[clean]) - np.mean(noise_tr[clean]), 1e-8)))
        subs["s4_ccc_true"][target] = recalibrate(subs["s3_context"][target], mu, sd_true)
        subs["s5_ccc_obs"][target] = recalibrate(subs["s3_context"][target], mu, sd_obs)
        metrics.update({f"{d}_target_mean": mu, f"{d}_sd_obs": sd_obs, f"{d}_sd_true": sd_true})

        # diagnostics
        var_true = np.var(obs_tr[ok]) - np.mean(noise_tr[ok])
        r2_prior = 1 - tau2_ctx / tau2_src  # share of between-speech variance explained beyond source
        metrics.update({
            f"{d}_s2_pooled_mean": float(s2_src.mean()),
            f"{d}_mean_noise_var": float(np.mean(noise_tr[ok])),
            f"{d}_var_true_est": float(var_true),
            f"{d}_reliability_raw": float(var_true / np.var(obs_tr[ok])),
            f"{d}_tau2_source": float(tau2_src),
            f"{d}_tau2_context": float(tau2_ctx),
            f"{d}_prior_r2_beyond_source": float(r2_prior),
            f"{d}_test_frac_nohit": float(np.mean(~np.isfinite(noise_te))),
            f"{d}_test_corr_s1_s3": float(np.corrcoef(subs['s1_raw'][target], subs['s3_context'][target])[0, 1]),
        })
        sc = self_check(obs_tr[ev], noise_tr[ev], s2_row[ev],
                        {"source": (pri_src_tr[ev], tau2_src), "context": (pri_ctx_ev, tau2_ctx)}, rng)
        metrics[f"{d}_prior_n_iter"] = int(model.n_iter_)
        n_pool = np.expm1(tr.loc[clean, "nrc_hit_count_log"].to_numpy()).round()
        sc = self_check_ccc(obs_tr[ev], noise_tr[ev], s2_row[ev], n_pool[n_pool > 0],
                            {"source": (pri_src_tr[ev], tau2_src), "context": (pri_ctx_ev, tau2_ctx)},
                            mu, sd_true, sd_obs, rng)
        metrics.update({f"{d}_{k}": v for k, v in sc.items()})
        metrics.update({f"{d}_{k}": v for k, v in sc.items()})

    out = Path(os.environ.get("GG_OUT_DIR", ROOT / "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    for name, sub in subs.items():
        sub.to_csv(out / f"gg_{name}{args.tag}{'_nrows' if args.nrows else ''}.csv", index=False)
    metrics["runtime_s"] = time.time() - t0
    save_metrics(metrics)
    for k, v in metrics.items():
        print(f"{k:45s} {v:.5g}")
    print("run dir:", run_dir(), "| submissions in", out)


if __name__ == "__main__":
    main()
