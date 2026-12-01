# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Run the audit for one scorer: certificates + explanations for every claim, written as JSON.

  python -m emotion_audit.run --scores scores.parquet --name final_model \
      [--scorer package.module:function] [--cross-lingual] [--claims emotion_audit/claims.json]

Swap the score table (and optionally the callable) to re-audit with the team's final model.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .explain import oaxaca, surrogate_shift
from .scorer import Scorer, load_callable, load_table
from .trials import certify, design

CFG = {"min_effect": 0.05, "stability": 0.8, "n_rescore": 8000, "dropout": 0.2, "seed": 0,
       "masks": ["adresse", "institution", "elisions"]}


GROUPS = {
    "AN": ("Assemblée nationale", {"source": ["assemblee"]}),
    "SEN": ("Sénat", {"source": ["senat"]}),
    "COM": ("Chambre des communes", {"source": ["uk_commons"]}),
    "CON": ("Congrès des États-Unis", {"source": ["us_congress"]}),
    "HOU": ("Chambre des représentants (US)", {"source": ["us_congress"], "chamber": ["basse"]}),
    "SUS": ("Sénat des États-Unis", {"source": ["us_congress"], "chamber": ["haute"]}),
}


WINDOWS = [(y, y + 4) for y in range(1988, 2027, 5)]   # 1988-1992, ..., 2023-2027


def atlas(meta: pd.DataFrame, windows: bool = False) -> list[dict]:
    """Every pair of parliaments / chambers and every within-parliament trend, on both axes."""
    from .trials import select
    years = {}
    for k, (_, spec) in GROUPS.items():
        y = meta.loc[select(meta, spec, [0, 9999]), "year"].value_counts()
        y = y[y >= 1000].index                      # ignore years with almost no speeches
        years[k] = [int(y.min()), int(y.max())]
    out = []
    keys = list(GROUPS)
    for axis in ("valence", "arousal"):
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if {a, b} in ({"CON", "HOU"}, {"CON", "SUS"}):
                    continue
                per = [max(years[a][0], years[b][0]), min(years[a][1], years[b][1])]
                if per[0] >= per[1]:
                    continue
                out.append({"id": f"atlas-{axis}-{a}-{b}", "titre": f"{GROUPS[b][0]} vs {GROUPS[a][0]}", "axe": axis,
                            "type": "gap", "A": GROUPS[a][1], "B": GROUPS[b][1], "sens": 1, "periode": per,
                            "groupes": [a, b]})
                for w0, w1 in WINDOWS if windows else []:
                    wp = [max(per[0], w0), min(per[1], w1)]
                    if wp[1] - wp[0] >= 2:              # at least three years in the window
                        out.append({"id": f"atlas-{axis}-{a}-{b}-{w0}", "titre": f"{GROUPS[b][0]} vs {GROUPS[a][0]}",
                                    "axe": axis, "type": "gap", "A": GROUPS[a][1], "B": GROUPS[b][1], "sens": 1,
                                    "periode": wp, "groupes": [a, b], "fenetre": [w0, w1]})
            out.append({"id": f"atlas-{axis}-{a}-trend", "titre": f"Évolution : {GROUPS[a][0]}", "axe": axis, "type": "trend",
                        "groupe": GROUPS[a][1], "sens": 1, "periode": years[a], "groupes": [a]})
    return out


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=Path("outputs/audit"), help="folder written by emotion_audit.data")
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--valence-col", default="valence")
    ap.add_argument("--arousal-col", default="arousal")
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--scorer", default=None, help="optional callable module:function(texts, lang) -> (n, 2)")
    ap.add_argument("--cross-lingual", action="store_true", help="declare FR and EN scores comparable")
    ap.add_argument("--claims", type=Path, default=Path(__file__).with_name("claims.json"))
    ap.add_argument("--only", nargs="*", help="claim ids to run")
    ap.add_argument("--atlas", action="store_true", help="also audit every pair of parliaments and every trend")
    ap.add_argument("--windows", action="store_true", help="with --atlas: also every pair in 5-year windows")
    ap.add_argument("--resume", action="store_true", help="reuse claims already audited in the output folder")
    ap.add_argument("--out", type=Path, default=Path("outputs/audit/results"))
    ap.add_argument("--n-rescore", type=int, default=CFG["n_rescore"])
    ap.add_argument("--no-explain", action="store_true")
    a = ap.parse_args()
    cfg = {**CFG, "n_rescore": a.n_rescore}

    meta = pd.read_parquet(a.meta / "meta.parquet")
    table = load_table(a.scores, a.valence_col, a.arousal_col)
    df = meta.merge(table, on=["split", "id"], how="inner")
    fn = load_callable(a.scorer)
    scorer = Scorer(a.name, table, fn, a.cross_lingual, a.note)
    texts = pd.read_parquet(a.meta / "texts.parquet") if (fn or not a.no_explain) else None
    claims = json.loads(a.claims.read_text())
    if a.atlas:
        claims += atlas(meta, a.windows)
    if a.only:
        claims = [c for c in claims if c["id"] in a.only]
    out = a.out / a.name
    out.mkdir(parents=True, exist_ok=True)
    coverage = {"meta": len(meta), "scored": int(df["valence"].notna().sum())}
    results = []
    for c in claims:
        done = out / f"{c['id']}.json"
        if a.resume and done.exists():
            results.append(json.loads(done.read_text()))
            continue
        t0 = time.time()
        r = certify(c, df, scorer, texts, cfg)
        if not a.no_explain and r["tests"]["comparabilite"]["pass"] and texts is not None:
            d = design(c, df)
            r["explication"] = {"mots": surrogate_shift(d, c, texts, seed=cfg["seed"]), "composition": oaxaca(d, c)}
        r["seconds"] = round(time.time() - t0, 1)
        results.append(r)
        (out / f"{c['id']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=_json))
        print(f"{c['id']:32s} {r['verdict']:22s} d={r['effect']:+.3f} missing={r['missing']} ({r['seconds']} s)", flush=True)
    summary = {"scorer": a.name, "note": a.note, "callable": a.scorer, "cross_lingual": a.cross_lingual,
               "config": cfg, "coverage": coverage, "claims": results}
    (out / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=_json))
    pd.DataFrame([{"id": r["claim"]["id"], "titre": r["claim"]["titre"], "verdict": r["verdict"], "effet_sd": r["effect"],
                   "non_evaluees": ",".join(r["missing"])} for r in results]).to_csv(out / "verdicts.csv", index=False)


if __name__ == "__main__":
    main()
