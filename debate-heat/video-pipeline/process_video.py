# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Process one debate video offline for the Debate Heat site.

    python tools/debate_heat/process_video.py VIDEO --id ID --title "..." --lang fr [--speakers 3]
    python tools/debate_heat/process_video.py --id ID --names "SPEAKER_00=Moderator,SPEAKER_01=Ms A"  # rename, re-index only

Stages (each cached in outputs/debate_heat/ID/, re-run only when missing or with --redo STAGE):
  asr      WhisperX: transcription, then word-level alignment (pre-trained models, allowed for Task 2 only)
  diar     pyannote.audio: who speaks when, overlapped speech (needs HF_TOKEN, see README.md)
  prosody  loudness and pitch (librosa pYIN) every 20 ms, no model involved
  index    the combined intensity index (heat_index.py) -> site/data/videos/ID.json
The video is copied to site/videos/ID.<ext> (not tracked by git: too large).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO / "outputs" / "debate_heat"
SITE = REPO / "site"
SR = 16000
HOP = 320  # 20 ms frames


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_audio(path: Path) -> np.ndarray:
    import whisperx  # noqa: PLC0415 (heavy import, only when needed)
    return whisperx.load_audio(str(path))


# ---------------------------------------------------------------- stages
def stage_asr(audio, lang: str, model_name: str) -> dict:
    import whisperx  # noqa: PLC0415
    log(f"ASR: WhisperX {model_name} on CPU (int8)")
    model = whisperx.load_model(model_name, "cpu", compute_type="int8", language=lang)
    res = model.transcribe(audio, batch_size=8, language=lang)
    log(f"ASR: {len(res['segments'])} segments, aligning words")
    am, meta = whisperx.load_align_model(language_code=lang, device="cpu")
    res = whisperx.align(res["segments"], am, meta, audio, "cpu", return_char_alignments=False)
    words = []
    for seg in res["segments"]:
        ws = seg.get("words", [])
        # Words the aligner could not place (numbers, symbols) get the time of their neighbours.
        for i, w in enumerate(ws):
            if "start" not in w:
                prev = next((ws[j]["end"] for j in range(i - 1, -1, -1) if "end" in ws[j]), seg["start"])
                nxt = next((ws[j]["start"] for j in range(i + 1, len(ws)) if "start" in ws[j]), seg["end"])
                w["start"], w["end"] = prev, max(prev, nxt)
            words.append({"w": w["word"].strip(), "t0": round(float(w["start"]), 3), "t1": round(float(w["end"]), 3)})
    return {"lang": lang, "model": model_name, "words": [w for w in words if w["w"]]}


def stage_diar(audio, n: int | None, lo: int | None, hi: int | None) -> dict:
    import torch  # noqa: PLC0415
    from pyannote.audio import Pipeline  # noqa: PLC0415
    import pyannote.audio  # noqa: PLC0415
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Diarisation needs a Hugging Face token in HF_TOKEN (see tools/debate_heat/README.md).")
    v4 = int(pyannote.audio.__version__.split(".")[0]) >= 4
    name = "pyannote/speaker-diarization-community-1" if v4 else "pyannote/speaker-diarization-3.1"
    log(f"Diarisation: {name}")
    pipe = Pipeline.from_pretrained(name, token=token) if v4 else Pipeline.from_pretrained(name, use_auth_token=token)
    kw = {k: v for k, v in (("num_speakers", n), ("min_speakers", lo), ("max_speakers", hi)) if v}
    out = pipe({"waveform": torch.from_numpy(audio)[None], "sample_rate": SR}, **kw)
    ann = getattr(out, "speaker_diarization", out)
    turns = [[round(s.start, 3), round(s.end, 3), str(k)] for s, _, k in ann.itertracks(yield_label=True)]
    log(f"Diarisation: {len(turns)} turns, {len({t[2] for t in turns})} speakers")
    return {"model": name, "turns": turns}


def stage_prosody(audio) -> dict:
    import librosa  # noqa: PLC0415
    log("Prosody: loudness and pitch")
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=HOP)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-5))
    f0, voiced, _ = librosa.pyin(audio, fmin=65, fmax=450, sr=SR, frame_length=1024, hop_length=HOP)
    f0 = np.where(voiced, f0, np.nan)
    n = min(len(db), len(f0))
    return {"hop": HOP / SR, "db": db[:n].astype(np.float32), "f0": f0[:n].astype(np.float32)}


# ---------------------------------------------------------------- words, speakers, subtitles
def attach_speakers(words: list[dict], turns: list) -> list[dict]:
    for w in words:
        best, bo = None, 0.0
        for t0, t1, s in turns:
            o = min(w["t1"], t1) - max(w["t0"], t0)
            if o > bo:
                best, bo = s, o
        if best is None:   # between two turns: the nearest one
            mid = (w["t0"] + w["t1"]) / 2
            best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2] if turns else "SPEAKER_00"
        w["spk"] = best
    return words


def make_cues(words: list[dict]) -> list[dict]:
    """Subtitle cues: one speaker, cut at a pause > 0.8 s, after a sentence end, or past 14 words / 6 s."""
    cues, cur = [], None
    for w in words:
        if cur and (w["spk"] != cur["spk"] or w["t0"] - cur["t1"] > 0.8 or len(cur["w"]) >= 14
                    or w["t1"] - cur["t0"] > 6 or re.search(r"[.!?…]$", cur["w"][-1])):
            cues.append(cur); cur = None
        if not cur:
            cur = {"t0": w["t0"], "t1": w["t1"], "spk": w["spk"], "w": []}
        cur["w"].append(w["w"]); cur["t1"] = w["t1"]
    if cur:
        cues.append(cur)
    return [{"t0": round(c["t0"], 2), "t1": round(max(c["t1"], c["t0"] + 0.5), 2), "spk": c["spk"], "text": " ".join(c["w"])} for c in cues]


def rename(items, names: dict, key="spk"):
    for x in items:
        x[key] = names.get(x[key], x[key])
    return items


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", type=Path, help="video or audio file (needed the first time)")
    ap.add_argument("--id", required=True, help="short identifier, used in file names (e.g. an-2026-11-qag)")
    ap.add_argument("--title"); ap.add_argument("--source", help="where the video comes from (cited on the site)")
    ap.add_argument("--lang", choices=["fr", "en"])
    ap.add_argument("--model", default="small", help="Whisper model: tiny, base, small, medium, large-v3")
    ap.add_argument("--speakers", type=int); ap.add_argument("--min-speakers", type=int); ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--names", help='"SPEAKER_00=Name,SPEAKER_01=Name" (kept in names.json)')
    ap.add_argument("--mods", help="comma-separated names of the moderators / chairs (no heat alerts for them)")
    ap.add_argument("--nrc-project", help="folder of the NRC-TF-IDF project (default: NRC_PROJECT or ~/Documents/Hackathon/Projet attaque thermometre)")
    ap.add_argument("--redo", action="append", default=[], choices=["asr", "diar", "prosody"])
    a = ap.parse_args()

    wd = WORK / a.id
    wd.mkdir(parents=True, exist_ok=True)
    meta_p = wd / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    for k in ("title", "source", "lang"):
        if getattr(a, k):
            meta[k] = getattr(a, k)
    if a.video:
        meta["file"] = str(a.video.resolve())
    if a.mods is not None:
        meta["mods"] = [x.strip() for x in a.mods.split(",") if x.strip()]
    if not meta.get("file") or not meta.get("lang"):
        raise SystemExit("First run: give the video file and --lang.")
    meta.setdefault("title", a.id)
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    src = Path(meta["file"])

    audio = None
    def audio_():
        nonlocal audio
        if audio is None:
            log(f"Reading {src.name}")
            audio = load_audio(src)
        return audio

    p_asr, p_dia, p_pro = wd / "asr.json", wd / "diarization.json", wd / "prosody.npz"
    if not p_asr.exists() or "asr" in a.redo:
        p_asr.write_text(json.dumps(stage_asr(audio_(), meta["lang"], a.model), ensure_ascii=False), encoding="utf-8")
    if not p_pro.exists() or "prosody" in a.redo:
        np.savez_compressed(p_pro, **stage_prosody(audio_()))
    # Last of the heavy stages: it is the only one that needs a Hugging Face token.
    if not p_dia.exists() or "diar" in a.redo:
        p_dia.write_text(json.dumps(stage_diar(audio_(), a.speakers, a.min_speakers, a.max_speakers)), encoding="utf-8")
    asr = json.loads(p_asr.read_text(encoding="utf-8"))
    dia = json.loads(p_dia.read_text(encoding="utf-8"))
    pz = np.load(p_pro)
    pros = {"hop": float(pz["hop"]), "db": pz["db"], "f0": pz["f0"]}
    duration = len(pros["db"]) * pros["hop"]

    names_p = wd / "names.json"
    names = json.loads(names_p.read_text(encoding="utf-8")) if names_p.exists() else {}
    if a.names:
        names.update(dict(x.split("=", 1) for x in a.names.split(",") if "=" in x))
    labels = sorted({t[2] for t in dia["turns"]})
    for i, s in enumerate(labels):
        names.setdefault(s, f"Speaker {i + 1}")
    names_p.write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")

    sys.path.insert(0, str(HERE))
    from heat_index import Index, WEIGHTS, VOICE_MIX  # noqa: PLC0415
    from nrc_text import TextScorer, project_dir  # noqa: PLC0415
    words = attach_speakers([dict(w) for w in asr["words"]], dia["turns"])
    rename(words, names)
    cues = make_cues(words)
    turns = [[t0, t1, names.get(s, s)] for t0, t1, s in dia["turns"]]
    log("Index: scoring")
    scorer = TextScorer(project_dir(a.nrc_project), meta["lang"])
    idx = Index(words, cues, turns, pros, scorer, meta.get("mods", []))
    res = idx.run(duration)

    # Video next to the site (ignored by git), and the analysis the site reads.
    vdir = SITE / "videos"; vdir.mkdir(exist_ok=True)
    vname = f"{a.id}{src.suffix.lower()}"
    if not (vdir / vname).exists() or (vdir / vname).stat().st_size != src.stat().st_size:
        shutil.copy(src, vdir / vname)
    out = {"version": 1, "id": a.id, "title": meta["title"], "source": meta.get("source", ""), "lang": meta["lang"],
           "duration": round(duration, 2), "video": f"videos/{vname}",
           "spks": [names.get(s, s) for s in labels], "mods": [m for m in meta.get("mods", [])],
           "med": scorer.med,
           "method": {"asr": f"WhisperX {asr['model']}", "diarization": dia["model"], "text": "NRC-TF-IDF (rc), parliamentary window ranks",
                      "weights": WEIGHTS, "voice_mix": VOICE_MIX},
           "cues": cues, "turns": res["turns"], "steps": res["steps"]}
    ddir = SITE / "data" / "videos"; ddir.mkdir(parents=True, exist_ok=True)
    (ddir / f"{a.id}.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    cat_p = ddir / "index.json"
    cat = json.loads(cat_p.read_text(encoding="utf-8")) if cat_p.exists() else []
    cat = [c for c in cat if c["id"] != a.id] + [{"id": a.id, "title": meta["title"], "source": meta.get("source", ""),
                                                   "lang": meta["lang"], "duration": round(duration), "speakers": len(labels)}]
    cat_p.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"wrote {ddir / (a.id + '.json')} ({len(cues)} subtitles, {len(res['steps'])} readings); speaker names in {names_p}")


if __name__ == "__main__":
    main()
