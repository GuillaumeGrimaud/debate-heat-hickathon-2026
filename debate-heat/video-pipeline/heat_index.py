# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Debate Heat combined intensity index, computed offline on a processed video.

Three parts, each turned into a rank from 0 to 100 (50 = usual):
  text    : NRC-TF-IDF arousal of the last words (rc's model), ranked among parliamentary windows of the
            same length. Weak on short windows (split-half reliability 0.17 to 0.36 between 30 and
            120 words), so its weight grows with the number of lexicon words read: n / (n + 63).
  voice   : loudness, pitch and speaking rate of the speaker, each compared with that speaker's own
            usual level in the video (median and spread), over the last VOICE_WIN seconds.
  overlap : share of the last VOICE_WIN seconds where two people speak at once (pyannote).
Intensity = weighted mean of the parts available; reliability = share of the full weight available.
Tone = NRC-TF-IDF valence rank (text only). The site's temperature stays T = I + 0.3 (50 - tone).
Weights and windows below are chosen, not fitted: there is no labelled debate data to fit them.
"""
from __future__ import annotations

import math
import re

import numpy as np

WEIGHTS = {"text": 0.40, "voice": 0.45, "overlap": 0.15}
VOICE_MIX = {"loud": 0.5, "pitch": 0.3, "rate": 0.2}
STEP = 2.0              # seconds between two readings (same as the site)
VOICE_WIN = 10.0        # seconds of voice and overlap behind each reading
TEXT_WIN = 30.0         # seconds of words behind a debate reading
TEXT_MAX = 60           # at most this many words in a debate reading
SPK_WIN, SPK_WORDS = 60.0, 60   # a speaker's reading: their last 60 words of the last 60 s
ACTIVE = 20.0           # a speaker is "active" if they spoke in the last 20 s
TEXT_FULL = 0.5         # text reliability n / (n + 63) at which the text gets its full weight (63 words)
OVERLAP_FULL = 0.25     # share of overlapped speech that reads as 100
RAPID_WIN = 30.0
MOD = re.compile(r"modérat|moderat|présentat|animat|journalist|host|chair|président de séance|speaker of", re.I)


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def robust(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan"), float("nan")
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    return med, max(mad, 1e-6)


class Index:
    def __init__(self, words, cues, diar, pros, scorer, mods):
        """words: [{w, t0, t1, spk}] ; cues: [{t0, t1, spk, text}] ; diar: [(t0, t1, spk)] ;
        pros: {hop, db, f0} per-frame arrays ; scorer: nrc_text.TextScorer ; mods: moderator names."""
        self.words, self.cues, self.diar, self.scorer = words, cues, diar, scorer
        self.mods = set(mods)
        self.hop = pros["hop"]
        n = len(pros["db"])
        self.db = pros["db"]
        self.semi = 12 * np.log2(np.where(np.isfinite(pros["f0"]) & (pros["f0"] > 0), pros["f0"], np.nan) / 100.0)
        # Frame owner: the only diarised speaker at that time; None when silent or overlapped.
        self.spks = sorted({s for *_, s in diar} | {w["spk"] for w in words})
        cover = np.zeros((len(self.spks), n), dtype=bool)
        for t0, t1, s in diar:
            cover[self.spks.index(s), int(t0 / self.hop):int(math.ceil(t1 / self.hop))] = True
        self.cover = cover
        self.overlap = cover.sum(axis=0) >= 2
        self.owner = np.where(cover.sum(axis=0) == 1, cover.argmax(axis=0), -1)
        # Voiced frames only: silences and pauses between words would pull loudness down.
        self.voiced = np.isfinite(self.semi)
        # Speaker baselines over the whole video: loudness and pitch on their own voiced frames,
        # articulation rate (words per second of word duration, pauses excluded) per subtitle cue.
        self.base = {}
        for i, s in enumerate(self.spks):
            mine = (self.owner == i) & self.voiced
            rates = []
            for c in cues:
                if c["spk"] == s:
                    r = self.artic([w for w in words if w["spk"] == s and c["t0"] <= w["t0"] < c["t1"]])
                    if r is not None:
                        rates.append(r)
            self.base[s] = {"loud": robust(self.db[mine]), "pitch": robust(self.semi[mine]), "rate": robust(np.array(rates))}

    @staticmethod
    def artic(ws: list[dict]) -> float | None:
        """Words per second of speech, pauses between words excluded."""
        d = sum(max(w["t1"] - w["t0"], 0.05) for w in ws)
        return len(ws) / d if len(ws) >= 3 and d > 0.5 else None

    def is_mod(self, s: str) -> bool:
        return s in self.mods or bool(MOD.search(s))

    # ---------------------------------------------------------------- parts
    def voice(self, s: str, a: float, b: float) -> tuple[float | None, float, dict]:
        """(rank 0-100, reliability 0-1, z-scores) of speaker s between a and b."""
        i = self.spks.index(s)
        fa, fb = max(0, int(a / self.hop)), int(b / self.hop)
        mine = (self.owner[fa:fb] == i) & self.voiced[fa:fb]
        secs = mine.sum() * self.hop
        if secs < 1:
            return None, 0.0, {}
        base, z = self.base[s], {}
        for k, arr in (("loud", self.db), ("pitch", self.semi)):
            med, sd = base[k]
            vals = arr[fa:fb][mine]
            if np.isfinite(med) and len(vals) >= 25:
                z[k] = float(np.clip((np.median(vals) - med) / sd, -4, 4))
        r = self.artic([w for w in self.words if w["spk"] == s and a <= w["t0"] < b])
        med, sd = base["rate"]
        if np.isfinite(med) and r is not None:
            z["rate"] = float(np.clip((r - med) / sd, -4, 4))
        if not z:
            return None, 0.0, {}
        wsum = sum(VOICE_MIX[k] for k in z)
        zz = sum(VOICE_MIX[k] * v for k, v in z.items()) / wsum
        return 100 * phi(zz), min(1.0, secs / 3.0), z

    def overlap_part(self, a: float, b: float, s: str | None = None) -> float:
        fa, fb = max(0, int(a / self.hop)), int(b / self.hop)
        ov = self.overlap[fa:fb]
        if s is not None:   # only overlaps this speaker is part of
            ov = ov & self.cover[self.spks.index(s), fa:fb]
        share = ov.mean() if len(ov) else 0.0
        return 100 * min(1.0, share / OVERLAP_FULL)

    def text_part(self, text: str):
        r = self.scorer.read(text) if text.strip() else None
        if r is None:
            return None, None, 0.0, r
        return r["a"], r["v"], min(1.0, r["rel"] / TEXT_FULL), r

    @staticmethod
    def combine(parts: dict) -> tuple[float | None, int]:
        """parts: {name: (rank or None, reliability)} -> (intensity, reliability 0-100)."""
        num = den = 0.0
        for k, (x, r) in parts.items():
            if x is None or r <= 0:
                continue
            num += WEIGHTS[k] * r * x
            den += WEIGHTS[k] * r
        full = sum(WEIGHTS[k] for k in parts)
        return (num / den if den > 0 else None), round(100 * den / full) if full else 0

    # ---------------------------------------------------------------- readings
    def last_words(self, t: float, win: float, cap: int, s: str | None = None) -> str:
        ws = [w for w in self.words if t - win < w["t1"] <= t and (s is None or w["spk"] == s)]
        return " ".join(w["w"] for w in ws[-cap:])

    def reading(self, t: float, s: str | None = None) -> dict:
        if s is None:
            text = self.last_words(t, TEXT_WIN, TEXT_MAX)
            ta, tv, tr, raw = self.text_part(text)
            # Debate voice: speaking-time weighted mean of the speakers heard in the window.
            vs = [(self.voice(x, t - VOICE_WIN, t), x) for x in self.spks]
            vs = [(v, r) for (v, r, _), _ in vs if v is not None]
            vv = sum(v * r for v, r in vs) / sum(r for _, r in vs) if vs else None
            vr = max((r for _, r in vs), default=0.0)
            parts = {"text": (ta, tr), "voice": (vv, vr), "overlap": (self.overlap_part(t - VOICE_WIN, t), 1.0)}
        else:
            text = self.last_words(t, SPK_WIN, SPK_WORDS, s)
            ta, tv, tr, raw = self.text_part(text)
            vv, vr, _ = self.voice(s, t - VOICE_WIN, t)
            parts = {"text": (ta, tr), "voice": (vv, vr), "overlap": (self.overlap_part(t - VOICE_WIN, t, s), 1.0)}
        I, rel = self.combine(parts)
        out = {"a": r1(I), "v": r1(tv), "rel": rel, "comp": {k: r1(x) for k, (x, _) in parts.items()}}
        if s is None:
            ev = self.scorer.events(text)
            agg: dict[str, float] = {}
            for e in ev:
                d = (e["a"] - self.scorer.med["arousal"]) - 0.3 * (e["v"] - self.scorer.med["valence"]) / 2
                agg[e["w"]] = agg.get(e["w"], 0.0) + d * e["weight"]
            out["drv"] = [w for w, d in sorted(agg.items(), key=lambda x: -x[1]) if d > 0][:5]
        return out

    def turn(self, tr: dict) -> dict:
        ta, tv, trel, raw = self.text_part(tr["text"])
        vv, vr, z = self.voice(tr["spk"], tr["t0"], tr["t1"])
        parts = {"text": (ta, trel), "voice": (vv, vr), "overlap": (self.overlap_part(tr["t0"], tr["t1"], tr["spk"]), 1.0)}
        I, rel = self.combine(parts)
        return {"a": r1(I), "v": r1(tv), "rel": rel, "comp": {k: r1(x) for k, (x, _) in parts.items()},
                "z": {k: round(v, 2) for k, v in z.items()}, "events": self.scorer.events(tr["text"])}

    def run(self, end: float) -> dict:
        turns = []
        for c in self.cues:
            last = turns[-1] if turns else None
            n = len(c["text"].split())
            if last and last["spk"] == c["spk"] and last["words"] + n <= 120 and c["t0"] - last["t1"] < 3:
                last["text"] += " " + c["text"]; last["t1"] = c["t1"]; last["words"] += n
            else:
                turns.append({"spk": c["spk"], "t0": c["t0"], "t1": c["t1"], "text": c["text"], "words": n})
        for tr in turns:
            tr.update(self.turn(tr))
        steps = []
        t = STEP
        while t <= end + 0.01:
            st = {"t": round(t, 2), **self.reading(t)}
            recent = [c for c in self.cues if not self.is_mod(c["spk"]) and t - RAPID_WIN < c["t0"] <= t]
            st["changes"] = sum(1 for i in range(1, len(recent)) if recent[i]["spk"] != recent[i - 1]["spk"])
            st["spk"] = {}
            for s in self.spks:
                active = any(c["spk"] == s and c["t1"] > t - ACTIVE and c["t0"] <= t for c in self.cues)
                st["spk"][s] = {**self.reading(t, s), "active": active} if active else {"active": False}
            steps.append(st)
            t += STEP
        return {"turns": turns, "steps": steps}


def r1(x):
    return None if x is None else round(float(x), 1)
