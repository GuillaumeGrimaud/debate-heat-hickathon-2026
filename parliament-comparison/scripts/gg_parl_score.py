# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Score every speech (train + test + Italy) with the parliament-agnostic model of gg_universal.py,
for the cross-parliament comparison (Task 2). No parliament is scored by a model that saw it.

- feature set `en` (English-translation glove_* + en_*), labels nrc_<d>_mean with n >= 1,
  same Ridge + HistGBR average and same length-bucket CCC recalibration as gg_universal.py;
- each of the 4 parliaments (train AND test rows) is scored by a model trained on the train rows
  of the 3 other parliaments (leave-one-parliament-out), so between-parliament differences cannot
  come from the model memorising a parliament; Italy is scored by the model trained on all 4;
- placeholders removed; duplicates within a file removed (one row per (source, text)).

Output: $GG_OUT_DIR/gg_parl_scores.parquet with id, split, source, date, n, raw nrc means,
model scores (uncalibrated and calibrated), and a few rhetorical / style features.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import gg_universal as gu  # noqa: E402

DATA = gu.DATA
CAP = int(os.environ.get("GG_CAP", 120_000))
KEEP = ["log_n_words", "question_density", "exclamation_density", "native_question_sentence_fraction",
        "native_exclamation_sentence_fraction", "en_pronoun_i_density", "en_pronoun_we_density",
        "en_pronoun_you_density", "en_pronoun_they_density", "en_negation_density", "en_hedging_density",
        "en_certainty_density", "en_obligation_density", "en_confrontation_density",
        "en_cooperation_density", "en_thanks_density", "en_polite_address_density", "en_emphasis_density",
        "en_intensifier_density", "en_positive_frame_density", "en_negative_frame_density",
        "en_evidence_density", "native_applause_cue", "native_laughter_cue", "native_interruption_cue",
        "interruption_cue_present", "ctx_extreme_negative_fraction", "ctx_extreme_positive_fraction",
        "ctx_high_arousal_fraction", "ctx_negative_high_arousal_fraction", "nrc_word_coverage",
        "nrc_D_mean", "type_token_ratio", "mean_words_per_sentence"]


def load(split):
    df = pd.read_parquet(DATA / f"{split}.parquet")
    fl = pd.read_parquet(DATA / f"{split}_textflags.parquet")
    df = df.merge(fl, on="id", validate="1:1")
    df = df[~df["is_placeholder"].astype(bool) & ~df["is_duplicate"].astype(bool)]
    df["split"] = split
    return gu.add_n(df.reset_index(drop=True))


def main():
    t0 = time.time()
    tr, te = load("train"), load("test")
    it = gu.add_n(pd.read_parquet(DATA / "italia.parquet")); it["split"] = "italia"; it["source"] = "italia"
    cols = gu.feature_sets([c for c in tr.columns if c in it.columns])["en"]
    shares = pd.Series(gu.bucket(te.loc[te["n"] >= 1, "n"])).value_counts(normalize=True)
    allx = pd.concat([tr, te, it], ignore_index=True)
    lab = (allx["split"] == "train").to_numpy() & (allx["n"] >= 1).to_numpy()
    rng = np.random.default_rng(gu.SEED)
    capped = np.zeros(len(allx), bool)
    for p in gu.PARLIAMENTS:
        idx = np.flatnonzero(lab & (allx["source"] == p).to_numpy())
        capped[rng.choice(idx, min(CAP, len(idx)), replace=False)] = True
    b_all = gu.bucket(allx["n"])
    out = allx[["id", "split", "source", "date", "n"] + [c for c in KEEP if c in allx]].copy()
    for d in ["V", "A"]:
        y = allx[f"nrc_{d}_mean"].to_numpy(float)
        out[f"raw_{d}"] = y
        pred = np.full(len(allx), np.nan)
        for p in gu.PARLIAMENTS + ["italia"]:
            score = (allx["source"] == p).to_numpy()
            fit = capped & ~score
            m = gu.DenseModel(cols).fit(allx[fit], y[fit], gu.length_weights(allx.loc[fit, "n"].to_numpy(), shares))
            pred[score] = m.predict(allx[score])["avg"]
            print(f"[{d}] scored {p}: {score.sum()} rows ({time.time()-t0:.0f}s)", flush=True)
        oof = lab & (allx["source"] != "italia").to_numpy()
        w = gu.length_weights(allx.loc[oof, "n"].to_numpy(), shares)
        params = gu.calib_fit(pred[oof], y[oof], w, b_all[oof])
        out[f"model_{d}"] = pred
        out[f"model_{d}_cal"] = gu.calib_apply(pred.copy(), b_all, params)
        for p in gu.PARLIAMENTS + ["italia"]:
            m_ = (allx["source"] == p).to_numpy() & (allx["n"] >= 1).to_numpy()
            print(f"[{d}] {p}: CCC(model_cal, raw) = {gu.ccc(out.loc[m_, f'model_{d}_cal'], y[m_]):.3f}", flush=True)
    dst = Path(os.environ.get("GG_OUT_DIR", ROOT / "outputs")); dst.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst / "gg_parl_scores.parquet", index=False)
    print("done", len(out), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
