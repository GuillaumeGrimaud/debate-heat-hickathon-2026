# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Local CCC scenario test (no labels): "if the hidden target were column T, what CCC would
submitting candidate P get?" on the French Senate training rows.

Hypothesis from the team: the target is hidden in x_train. Without labels it cannot be checked
directly, so we score every candidate prediction against every plausible target definition built
from provided columns. Robust candidates score well across scenarios; the leaderboard (HFactory)
will tell which scenario is true.

Candidates / scenarios, per dimension d in {V, A}:
    mean       nrc_<d>_mean                       (submitted in outputs/gg_raw_all.csv)
    median     nrc_<d>_median
    midq       (nrc_<d>_q10 + nrc_<d>_q90) / 2
    balance    0.5 + (frac_above_060 - frac_below_040) / 2   (share of clearly +/- words)
    mean_cal   nrc_<d>_mean rescaled to the estimated noise-free spread (same mean)
    shrunk     nrc_<d>_mean shrunk toward the Senate mean by n / (n + s2 / tau2)

Usage:
    python scripts/gg_ccc_scenarios.py
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.runlog import run_dir, save_config, save_metrics  # noqa: E402

DATA = Path(os.environ.get("GG_DATA_DIR", ROOT / "data"))
SOURCE = "senat"
N_BINS = 20


def ccc(x, y) -> float:
    """Lin's concordance correlation coefficient."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = np.mean((x - x.mean()) * (y - y.mean()))
    return float(2 * cov / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def noise_params(obs: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Var(obs | n) = tau2 + s2 / n, weighted least squares on bins of n (see gg_senat_eb.py)."""
    r = obs - obs.mean()
    bins = pd.qcut(n, N_BINS, duplicates="drop")
    g = pd.DataFrame({"r2": r ** 2, "inv": 1 / n, "b": bins}).groupby("b", observed=True)
    v, x, c = g["r2"].mean().to_numpy(), g["inv"].mean().to_numpy(), g.size().to_numpy()
    sw = np.sqrt(c) / v
    tau2, s2 = np.linalg.lstsq(np.c_[np.ones_like(x), x] * sw[:, None], v * sw, rcond=None)[0]
    return max(float(tau2), 1e-8), max(float(s2), 1e-8)


def candidates(df: pd.DataFrame, d: str) -> dict[str, np.ndarray]:
    mean = df[f"nrc_{d}_mean"].to_numpy(float)
    n = np.expm1(df["nrc_hit_count_log"].to_numpy(float)).round()
    has = n > 0
    tau2, s2 = noise_params(mean[has], n[has])
    mu = mean[has].mean()
    sd_true = np.sqrt(tau2)
    k = np.where(has, n / (n + s2 / tau2), 0.0)
    return {
        "mean": mean,
        "median": df[f"nrc_{d}_median"].to_numpy(float),
        "midq": (df[f"nrc_{d}_q10"].to_numpy(float) + df[f"nrc_{d}_q90"].to_numpy(float)) / 2,
        "balance": 0.5 + (df[f"nrc_{d}_fraction_above_060"].to_numpy(float)
                          - df[f"nrc_{d}_fraction_below_040"].to_numpy(float)) / 2,
        "mean_cal": (mean - mean.mean()) / mean.std() * sd_true + mean.mean(),
        "shrunk": mu + k * (mean - mu),
    }


def main() -> None:
    cols = ["id", "source", "nrc_hit_count_log"] + [
        f"nrc_{d}_{s}" for d in "VA" for s in
        ("mean", "median", "q10", "q90", "fraction_above_060", "fraction_below_040")]
    df = pd.read_parquet(DATA / "train.parquet", columns=cols)
    df = df[df["source"] == SOURCE].reset_index(drop=True)
    save_config({"source": SOURCE, "rows": len(df), "data": "train (all Senate rows)",
                 "method": "CCC of each candidate vs each target scenario"})

    metrics: dict[str, float] = {}
    tables = {}
    for d in "VA":
        cand = candidates(df, d)
        names = list(cand)
        tab = pd.DataFrame([[ccc(cand[p], cand[t]) for t in names] for p in names],
                           index=[f"soumis: {p}" for p in names], columns=[f"cible: {t}" for t in names])
        tables[d] = tab
        for p in names:
            for t in names:
                metrics[f"{d}_ccc_pred_{p}_vs_target_{t}"] = float(tab.loc[f"soumis: {p}", f"cible: {t}"])
    avg = (tables["V"] + tables["A"]) / 2
    out = run_dir()
    for name, tab in {**tables, "moyenne_VA": avg}.items():
        tab.round(3).to_csv(out / f"ccc_scenarios_{name}.csv")
        print(f"\n=== CCC {name} (Sénat, {len(df)} lignes) ===")
        print(tab.round(3).to_string())
    save_metrics(metrics)
    print("\nrun dir:", out)


if __name__ == "__main__":
    main()
