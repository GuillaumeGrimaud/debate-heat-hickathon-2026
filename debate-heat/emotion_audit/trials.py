# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""The certificate: a claim is re-estimated under a battery of tests, whatever the scorer.

Claim types
  gap   : group B differs from group A on one axis (sens = expected sign of B - A).
  trend : one group's score changes over time (sens = expected sign of the slope, per decade).
Effects are in standard deviations of the scorer's output on the claim's population, adjusted for
length bins (and year, for gaps); 95 % intervals are clustered by sitting day.

Tests
  0 comparability  both groups scored on a common scale (same language, or a scorer declared cross-lingual)
  1 controls       adjusted effect, CI excludes 0 and |effect| >= min_effect
  2 stability      same sign in >= 80 % of years (gap) or of rolling 10-year windows (trend)
  3 placebo        effect survives deleting address / institution words / elisions (needs a callable)
  4 composition    effect survives removing procedural speeches (amendments, chairing)
  5 input noise    effect survives deleting 20 % of tokens at random (needs a callable)
  ref              sign agreement with the provided NRC means (information only, not in the verdict)
Verdict: certified (0-5 pass), fragile (0, 1, 2, 5 pass but 3 or 4 fails), not established otherwise,
refuted when the certified sign is opposite to the claim, not identifiable when test 0 fails.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .scorer import Scorer, drop_tokens, mask_words
from .stats import estimate

MASKS = {
    "adresse": {
        "en": [r"\bmr\b\.?", r"\bmrs\b\.?", r"\bms\b\.?", r"\bmadam\b", r"\bspeaker\b", r"\bpresident\b",
               r"\bgentle(?:man|woman|lady)\b", r"\blady\b", r"\bsenators?\b", r"\bchair(?:man|woman)?\b",
               r"\bpresiding officer\b", r"\btempore\b", r"\byield(?:s|ed)?\b", r"\bcolleagues?\b",
               r"\bdistinguished\b", r"\bhon\b\.?", r"\bhonourable\b", r"\bfriend\b", r"\bmembers?\b"],
        "fr": [r"\bmonsieur\b", r"\bmadame\b", r"\bmessieurs\b", r"\bmesdames\b", r"\bpr[ée]sidente?\b",
               r"\bministres?\b", r"\bcoll[èe]gues?\b", r"\bch[èe]re?s?\b", r"\brapporteure?s?\b",
               r"\bs[ée]nateurs?\b", r"\bs[ée]natrices?\b", r"\bd[ée]put[ée]e?s?\b"],
    },
    "institution": {
        "en": [r"\bhouse\b", r"\bsenate\b", r"\bcongress\b", r"\bfloor\b", r"\bchamber\b", r"\bparliament\b"],
        "fr": [r"\bassembl[ée]e\b", r"\bs[ée]nat\b", r"\bh[ée]micycle\b", r"\bgouvernement\b", r"\bparlement\b"],
    },
    "elisions": {"en": [], "fr": [r"\b(?:qu|[lmcdjnst])['’]"]},
}


def select(df: pd.DataFrame, spec: dict, period: list[int]) -> pd.Series:
    m = df["year"].between(*period)
    if "source" in spec:
        m &= df["source"].isin(spec["source"])
    if "chamber" in spec:
        m &= df["chamber"].isin(spec["chamber"])
    if "lang" in spec:
        m &= df["lang"].isin(spec["lang"])
    return m


def design(claim: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the claim with `key` (B indicator, or decades since start) and the standardised score `y`."""
    axis = claim["axe"]
    if claim["type"] == "gap":
        a, b = select(df, claim["A"], claim["periode"]), select(df, claim["B"], claim["periode"])
        d = df[a | b].copy()
        d["key"] = b[a | b].astype(float).to_numpy()
    else:
        d = df[select(df, claim["groupe"], claim["periode"])].copy()
        d["key"] = (d["year"] - claim["periode"][0]) / 10.0
    d = d[d[axis].notna()]
    d["y"] = (d[axis] - d[axis].mean()) / d[axis].std()
    d["cl"] = d["source"].astype(str) + d["date"].dt.strftime("%Y-%m-%d")
    return d


def effect(d: pd.DataFrame, claim: dict, y: str = "y") -> dict:
    controls = ["lenbin", "year"] if claim["type"] == "gap" else ["lenbin"]
    return estimate(d[y].to_numpy(float), d["key"].to_numpy(float), d, controls, d["cl"].to_numpy())


def passes(e: dict, sign: float, min_effect: float) -> bool:
    return bool(np.sign(e["d"]) == sign and (e["lo"] > 0 or e["hi"] < 0) and abs(e["d"]) >= min_effect)


def stability(d: pd.DataFrame, claim: dict, sign: float, min_n: int = 200) -> dict:
    signs = []
    if claim["type"] == "gap":
        for yr, g in d.groupby("year"):
            if g["key"].sum() >= min_n and (1 - g["key"]).sum() >= min_n:
                signs.append((int(yr), estimate(g["y"].to_numpy(), g["key"].to_numpy(), g, ["lenbin"], g["cl"].to_numpy())["d"]))
    else:
        y0, y1 = claim["periode"]
        for s in range(int(y0), int(y1) - 8):
            g = d[d["year"].between(s, s + 9)]
            if len(g) >= 10 * min_n:
                signs.append((s, estimate(g["y"].to_numpy(), g["key"].to_numpy(), g, ["lenbin"], g["cl"].to_numpy())["d"]))
    share = float(np.mean([np.sign(v) == sign for _, v in signs])) if signs else float("nan")
    return {"units": len(signs), "share_same_sign": share, "series": [[k, round(v, 4)] for k, v in signs]}


def subsample(d: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if "key" in d and d["key"].nunique() == 2:
        return pd.concat([g.sample(min(n, len(g)), random_state=seed) for _, g in d.groupby("key")])
    return d.sample(min(2 * n, len(d)), random_state=seed)


def rescoring_tests(d: pd.DataFrame, claim: dict, scorer: Scorer, texts: pd.DataFrame, cfg: dict, sign: float) -> dict:
    """Placebo and input-noise tests on a subsample, re-scored by the callable."""
    out = {}
    lang = d["lang"].iloc[0]
    j = 0 if claim["axe"] == "valence" else 1
    s = subsample(d, cfg["n_rescore"], cfg["seed"]).merge(texts, on=["split", "id"], how="left")
    s["text"] = s["text"].fillna("")
    base = scorer.rescore(s["text"].tolist(), lang)[:, j]
    mu, sd = np.nanmean(base), np.nanstd(base)
    s["y0"] = (base - mu) / sd
    ok = np.isfinite(s["y0"]) & np.isfinite(s[claim["axe"]])
    out["fidelity_callable_vs_table"] = float(pd.Series(base[ok]).corr(s.loc[ok, claim["axe"]].reset_index(drop=True), method="spearman"))
    out["base"] = effect(s[ok], claim, "y0")
    variants = {f"placebo_{m}": mask_words(s["text"].tolist(), MASKS[m][lang]) for m in cfg["masks"] if MASKS[m][lang]}
    variants["bruit"] = drop_tokens(s["text"].tolist(), cfg["dropout"], cfg["seed"])
    for name, tx in variants.items():
        s["yv"] = (scorer.rescore(tx, lang)[:, j] - mu) / sd
        okv = ok & np.isfinite(s["yv"])
        out[name] = effect(s[okv], claim, "yv")
        out[name]["pass"] = passes(out[name], sign, cfg["min_effect"])
        out[name]["ratio"] = out[name]["d"] / out["base"]["d"] if out["base"]["d"] else float("nan")
    return out


def certify(claim: dict, df: pd.DataFrame, scorer: Scorer, texts: pd.DataFrame | None, cfg: dict) -> dict:
    sign = float(claim["sens"])
    d = design(claim, df)
    langs = sorted(d["lang"].unique())
    r = {"claim": claim, "scorer": scorer.name, "n": int(len(d))}
    t = r["tests"] = {}
    t["comparabilite"] = {"langs": langs, "pass": len(langs) == 1 or scorer.cross_lingual}
    main = effect(d, claim)
    raw = estimate(d["y"].to_numpy(float), d["key"].to_numpy(float), d, [], d["cl"].to_numpy())
    est_sign = float(np.sign(main["d"]))
    t["controles"] = {**main, "brut": raw, "pass": passes(main, est_sign, cfg["min_effect"])}
    st = stability(d, claim, est_sign)
    t["stabilite"] = {**st, "pass": bool(st["share_same_sign"] >= cfg["stability"])}
    comp = effect(d[~d["procedural"]], claim)
    inside = effect(d[d["procedural"]], claim) if d["procedural"].sum() > 1000 else None
    t["composition"] = {**comp, "share_procedural": d.groupby("key")["procedural"].mean().round(4).to_dict()
                        if claim["type"] == "gap" else float(d["procedural"].mean()),
                        "ratio": comp["d"] / main["d"] if main["d"] else float("nan"), "within_procedural": inside,
                        "pass": passes(comp, est_sign, cfg["min_effect"])}
    ref_axis = "nrc_V" if claim["axe"] == "valence" else "nrc_A"
    dn = d[d[ref_axis].notna()].copy()
    dn["yr"] = (dn[ref_axis] - dn[ref_axis].mean()) / dn[ref_axis].std()
    ref = effect(dn, claim, "yr")
    t["reference_nrc"] = {**ref, "same_sign": bool(np.sign(ref["d"]) == est_sign)}
    if scorer.fn is not None and texts is not None and len(langs) == 1:
        rs = rescoring_tests(d, claim, scorer, texts, cfg, est_sign)
        placebo = {k: v for k, v in rs.items() if k.startswith("placebo_")}
        t["placebo"] = {"variants": placebo, "base": rs["base"], "fidelity": rs["fidelity_callable_vs_table"],
                        "pass": all(v["pass"] for v in placebo.values()) if placebo else None}
        t["bruit"] = {**rs["bruit"], "base": rs["base"]}
    else:
        t["placebo"] = {"pass": None, "why": "no callable scorer: re-scoring tests not evaluated"}
        t["bruit"] = {"pass": None, "why": "no callable scorer: re-scoring tests not evaluated"}
    r["verdict"], r["missing"] = verdict(t, est_sign, sign)
    r["verdict_by_sens"] = {str(k): verdict(t, est_sign, float(k))[0] for k in (1, -1)}
    r["effect"] = main["d"]
    return r


def verdict(t: dict, est_sign: float, sign: float) -> tuple[str, list[str]]:
    missing = [k for k in ("placebo", "bruit") if t[k]["pass"] is None]
    if not t["comparabilite"]["pass"]:
        return "non identifiable", missing
    core = t["controles"]["pass"] and t["stabilite"]["pass"] and t["bruit"]["pass"] is not False
    robust = t["composition"]["pass"] and t["placebo"]["pass"] is not False
    if core and robust:
        return ("certifiée" if est_sign == sign else "réfutée"), missing
    if core:
        return ("fragile" if est_sign == sign else "fragile, sens inverse"), missing
    return "non établie", missing
