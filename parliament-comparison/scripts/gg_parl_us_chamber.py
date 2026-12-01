# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Heuristic House / Senate label for us_congress speeches, from forms of address in the text.
House: "Mr./Madam Speaker", "Mr. Chairman", "gentleman/gentlewoman from", "Speaker pro tempore".
Senate: "Mr./Madam President", "Senator from", "Presiding Officer". Both or none -> unlabelled.
WARNING: these address words are themselves scored by the lexicons ("president" has negative valence
in the tg V4 lexicon), so any House/Senate emotion gap is mechanically contaminated (see the fiche)."""
import os, pandas as pd
D = os.environ.get("GG_DATA_DIR", "data"); OUT = os.environ.get("GG_OUT_DIR", "outputs")
H_RE = r"\b(?:Mr|Madam|Mrs|Ms)\.? (?:Speaker|Chair(?:man|woman)?)\b|\bgentle(?:man|woman|lady) from\b|\bSpeaker pro tempore\b"
S_RE = r"\b(?:Mr|Madam)\.? President\b|\bSenator from\b|\bPresiding Officer\b|\bthe Senate floor\b"
out = []
for sp in ["train", "test"]:
    for ch in pd.read_csv(f"{D}/x_{sp}_final.csv", usecols=["id", "source", "clean_text"], chunksize=200_000):
        ch = ch[ch.source == "us_congress"]; t = ch.clean_text.fillna("")
        h, s = t.str.contains(H_RE, regex=True), t.str.contains(S_RE, regex=True)
        lab = pd.Series(pd.NA, index=ch.index, dtype="string"); lab[h & ~s] = "us_house"; lab[s & ~h] = "us_senate"
        out.append(pd.DataFrame({"id": ch.id, "split": sp, "us_chamber": lab}))
u = pd.concat(out); u.to_parquet(f"{OUT}/us_chamber.parquet", index=False); print(u.us_chamber.value_counts(dropna=False))
