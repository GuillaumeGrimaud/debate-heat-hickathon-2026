# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Map the links between all provided features and build a reduced feature set.

Steps:
1. Spearman correlation between every numeric feature, on a source-stratified sample.
2. Hierarchical clustering on distance 1 - |rho| (average linkage); features whose |rho| with each
   other is >= --threshold end up in the same group.
3. In each group keep one representative: the feature most linked to the emotional measures
   (|rho| with nrc_V_mean or nrc_A_mean), ties broken by fewest near-constant values.
   The measures themselves (nrc_V_mean, nrc_A_mean, nrc_V_std, nrc_A_std, nrc_hit_count_log)
   are always kept because the scoring script needs them.
4. Also drop near-constant features (> 99.5 % identical values).

Outputs:
    runs/<run>/feature_groups.csv      one row per feature: family, group, kept, links
    runs/<run>/feature_links_top.csv   strongest pairwise links (|rho| >= 0.7)
    scripts/gg_selected_features.txt   kept feature list (versioned, read by other scripts)
    data/{train,test}_reduced.parquet  reduced datasets (git-ignored)

Usage:
    python scripts/gg_feature_links.py [--threshold 0.85] [--sample 200000]
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.runlog import run_dir, save_config, save_metrics  # noqa: E402

DATA = Path(os.environ.get("GG_DATA_DIR", ROOT / "data"))
META = ["id", "date", "source"]
MUST_KEEP = ["nrc_V_mean", "nrc_A_mean", "nrc_V_std", "nrc_A_std", "nrc_hit_count_log"]
SEED = 42


def family(col: str) -> str:
    """Feature family from its prefix (see data/Features_dictionary_EN_FR.xlsx)."""
    for p in ("nrc_V", "nrc_A", "nrc_D", "nrc", "ctx", "glove", "native", "en"):
        if col.startswith(p + "_"):
            return p
    return "style"


def stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    per = n // df["source"].nunique()
    return df.groupby("source", group_keys=False).apply(
        lambda g: g.sample(min(per, len(g)), random_state=SEED))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.85, help="|rho| to merge features")
    ap.add_argument("--sample", type=int, default=200_000)
    args = ap.parse_args()
    save_config(vars(args) | {"method": "spearman + average-linkage clustering", "seed": SEED})

    tr = pd.read_parquet(DATA / "train.parquet")
    feats = [c for c in tr.columns if c not in META]
    s = stratified_sample(tr, args.sample)

    # near-constant features
    top_share = s[feats].apply(lambda c: c.value_counts(normalize=True, dropna=False).iloc[0])
    constant = top_share[top_share > 0.995].index.tolist()
    feats_var = [c for c in feats if c not in constant]

    rho = s[feats_var].rank().corr().to_numpy()  # Spearman = Pearson on ranks
    rho = np.nan_to_num(rho)
    np.fill_diagonal(rho, 1.0)
    dist = np.clip(1 - np.abs(rho), 0, None)
    Z = linkage(squareform(dist, checks=False), method="average")
    groups = fcluster(Z, t=1 - args.threshold, criterion="distance")

    R = pd.DataFrame(rho, index=feats_var, columns=feats_var)
    link_emo = R[["nrc_V_mean", "nrc_A_mean"]].abs().max(axis=1)
    info = pd.DataFrame({
        "feature": feats_var,
        "family": [family(c) for c in feats_var],
        "group": groups,
        "rho_valence": R["nrc_V_mean"].round(3).to_numpy(),
        "rho_arousal": R["nrc_A_mean"].round(3).to_numpy(),
        "top_value_share": top_share[feats_var].round(3).to_numpy(),
    })
    # strongest partner of each feature
    Rabs = R.abs().where(~np.eye(len(R), dtype=bool))
    info["closest_feature"] = Rabs.idxmax(axis=1).to_numpy()
    info["closest_abs_rho"] = Rabs.max(axis=1).round(3).to_numpy()

    keep = set(c for c in MUST_KEEP if c in feats_var)
    must_groups = set(info.loc[info.feature.isin(keep), "group"])
    for g, sub in info.groupby("group"):
        if g in must_groups:
            continue
        best = sub.assign(score=link_emo[sub.feature].to_numpy() - 0.01 * sub.top_value_share)
        keep.add(best.sort_values("score", ascending=False).feature.iloc[0])
    info["kept"] = info.feature.isin(keep)
    info["group_size"] = info.groupby("group").feature.transform("size")
    const_rows = pd.DataFrame({"feature": constant, "family": [family(c) for c in constant],
                               "group": -1, "kept": False, "top_value_share": top_share[constant].round(3)})
    info = pd.concat([info, const_rows], ignore_index=True).sort_values(["family", "group", "feature"])

    out = run_dir()
    info.to_csv(out / "feature_groups.csv", index=False)
    iu = np.triu_indices(len(feats_var), 1)
    pairs = pd.DataFrame({"a": np.array(feats_var)[iu[0]], "b": np.array(feats_var)[iu[1]], "rho": rho[iu]})
    pairs = pairs[pairs.rho.abs() >= 0.7].sort_values("rho", key=np.abs, ascending=False)
    pairs.round(3).to_csv(out / "feature_links_top.csv", index=False)

    kept = [c for c in feats if c in keep]
    (ROOT / "scripts" / "gg_selected_features.txt").write_text("\n".join(kept) + "\n")
    for name in ("train", "test"):
        df = tr if name == "train" else pd.read_parquet(DATA / "test.parquet")
        df[META + kept].to_parquet(DATA / f"{name}_reduced.parquet", index=False)

    fam = info.groupby("family").agg(n=("feature", "size"), kept=("kept", "sum"))
    metrics = {"n_features": len(feats), "n_constant": len(constant), "n_groups": int(groups.max()),
               "n_kept": len(kept), "n_pairs_abs_rho_ge_0.7": len(pairs)}
    metrics |= {f"kept_{f}": int(r.kept) for f, r in fam.iterrows()}
    metrics |= {f"total_{f}": int(r.n) for f, r in fam.iterrows()}
    save_metrics(metrics)
    print(fam.to_string())
    print(metrics)
    print("run dir:", out)


if __name__ == "__main__":
    main()
