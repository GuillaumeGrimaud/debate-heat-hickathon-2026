"""Analyse a debate video beforehand, for the suggestions of the Debate Heat home page.

    python tools/precompute_debate.py video.mp4 --id macron-lepen --title "..." --subtitle "..." \
        --lang fr --speakers "Moderator*,Candidate A,Candidate B"

Innovation task only (organisers' exemption for pre-trained models and the team's own GPU); never the leaderboard.

Steps, all on this computer:
    1. speech-to-text with word times        faster-whisper (default large-v3-turbo)
    2. who speaks                            speaker embeddings (speechbrain ECAPA) on short windows, clustered
                                             into --n-speakers voices; each word takes the voice of its window
    3. tone and emotion of the text          emotion_audit/models_local.py, by windows of one speaker (~10 s)

Output, in --out (default site/debates):
    <id>.json     format "debate-heat-v1": speakers, segments (with word times), windows (scores)
    <id>.mp4      the video, re-encoded to 480p when above --max-mb (GitHub refuses files over 100 MB)
    index.json    the list read by the home page (at most 3 are shown)

Speakers: voices are numbered by first appearance and take the names of --speakers in that order; a name ending
with * is a moderator (not counted in exchanges, never flagged). The script prints the first words of each voice:
if the names are in the wrong order, run it again with --speakers reordered (steps 1 and 2 are cached in
<out>/.cache/<id>.json, so a re-run is quick). --fix "t0-t1=Name" forces a speaker over a time range.

Packages: pip install -r tools/requirements-precompute.txt ; ffmpeg on the PATH.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emotion_audit import models_local  # noqa: E402

SR = 16000
WIN, HOP = 1.5, 0.75          # speaker windows, seconds
SEG_MAX, SEG_GAP = 8.0, 1.0   # subtitle segments: at most 8 s, cut at a silence over 1 s
WIN_MAX, WIN_GAP = 10.0, 2.0  # scored windows: same values as the page (FUSION.win, FUSION.gap)


def audio(path: Path):
    import numpy as np

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def transcribe(path: Path, lang: str, model: str) -> list[dict]:
    """Words with their times: [{"w", "t0", "t1"}]."""
    from faster_whisper import WhisperModel

    m = WhisperModel(model, device="auto", compute_type="auto")
    segs, info = m.transcribe(str(path), language=lang, word_timestamps=True, vad_filter=True, beam_size=5,
                              condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in s.words or []:
            if w.word.strip():
                words.append({"w": w.word.strip(), "t0": round(float(w.start), 2), "t1": round(float(w.end), 2)})
        print(f"\r  transcribed up to {s.end / 60:.1f} min of {info.duration / 60:.1f}", end="", flush=True)
    print()
    return words


def diarize(wav, words: list[dict], n: int) -> list[int]:
    """A voice number for each word. Voices are numbered by first appearance."""
    import numpy as np
    import torch
    from sklearn.cluster import AgglomerativeClustering
    from speechbrain.inference.speaker import EncoderClassifier

    if n <= 1 or not words:
        return [0] * len(words)
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"})
    # Windows only where someone speaks.
    centers, t = [], words[0]["t0"]
    end = words[-1]["t1"]
    spoken = np.zeros(int(end / HOP) + 2, dtype=bool)
    for w in words:
        spoken[int(w["t0"] / HOP):int(w["t1"] / HOP) + 1] = True
    while t < end:
        if spoken[int(t / HOP)]:
            centers.append(t)
        t += HOP
    embs = []
    for i in range(0, len(centers), 64):
        batch = []
        for c in centers[i:i + 64]:
            a = max(0, int((c - WIN / 2) * SR))
            x = wav[a:a + int(WIN * SR)]
            batch.append(np.pad(x, (0, int(WIN * SR) - len(x))))
        with torch.inference_mode():
            e = enc.encode_batch(torch.from_numpy(np.stack(batch))).squeeze(1).cpu().numpy()
        embs.append(e)
        print(f"\r  voices: {min(i + 64, len(centers))} of {len(centers)} windows", end="", flush=True)
    print()
    embs = np.concatenate(embs)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    lab = AgglomerativeClustering(n_clusters=n, metric="cosine", linkage="average").fit_predict(embs)
    centers = np.array(centers)
    out = [int(lab[int(np.abs(centers - (w["t0"] + w["t1"]) / 2).argmin())]) for w in words]
    # Smooth: a word takes the majority voice of the 7 words around it (isolated flips are errors).
    sm = []
    for i in range(len(out)):
        near = out[max(0, i - 3):i + 4]
        sm.append(max(set(near), key=near.count))
    order: dict[int, int] = {}
    for v in sm:
        order.setdefault(v, len(order))
    return [order[v] for v in sm]


def diarize_pyannote(path: Path, words: list[dict], n: int) -> list[int]:
    """A voice number for each word, from pyannote speaker-diarization-community-1 (needs a Hugging Face token
    with the model's terms accepted). Each word takes the speaker turn that overlaps it most."""
    import torch
    from pyannote.audio import Pipeline

    p = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
    if torch.backends.mps.is_available():
        p.to(torch.device("mps"))
    wav = path.with_suffix(".diar.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", str(SR), str(wav)], check=True)
    try:
        r = p(str(wav), num_speakers=n)
    finally:
        wav.unlink(missing_ok=True)
    ann = getattr(r, "exclusive_speaker_diarization", None) or getattr(r, "speaker_diarization", r)
    turns = [(t.start, t.end, s) for t, _, s in ann.itertracks(yield_label=True)]
    out = []
    for w in words:
        mid = (w["t0"] + w["t1"]) / 2
        best = max(turns, key=lambda x: (min(x[1], w["t1"]) - max(x[0], w["t0"]), -min(abs(x[0] - mid), abs(x[1] - mid))))
        out.append(best[2])
    order: dict[str, int] = {}
    for v in out:
        order.setdefault(v, len(order))
    return [order[v] for v in out]


def segments(words: list[dict], names: list[str]) -> list[dict]:
    out, cur = [], None
    for w in words:
        new = (cur is None or w["spk"] != cur["spk"] or w["t0"] - cur["t1"] > SEG_GAP or w["t1"] - cur["t0"] > SEG_MAX
               or (re.search(r"[.!?…]$", cur["ws"][-1][0]) and w["t1"] - cur["t0"] > 3))
        if new:
            cur = {"t0": w["t0"], "t1": w["t1"], "spk": w["spk"], "ws": []}
            out.append(cur)
        cur["ws"].append([w["w"], w["t0"], w["t1"]])
        cur["t1"] = w["t1"]
    for g in out:
        g["text"] = " ".join(x[0] for x in g["ws"])
    return out


def windows(segs: list[dict]) -> list[dict]:
    out, w = [], None
    for g in segs:
        if w is None or w["spk"] != g["spk"] or g["t0"] - w["t1"] > WIN_GAP or g["t1"] - w["t0"] > WIN_MAX:
            w = {"t0": g["t0"], "t1": g["t1"], "spk": g["spk"], "text": g["text"]}
            out.append(w)
        else:
            w["t1"] = g["t1"]
            w["text"] += " " + g["text"]
    return out


def video(src: Path, dest: Path, max_mb: float, duration: float) -> None:
    if src.suffix.lower() == ".mp4" and src.stat().st_size <= max_mb * 1e6:
        if src.resolve() != dest.resolve():
            shutil.copy(src, dest)
        return
    kbps = max(200, int(max_mb * 0.92 * 8000 / max(duration, 1)) - 64)      # leaves room for 64 kb/s of sound
    print(f"  re-encoding the video to 480p at {kbps} kb/s to stay under {max_mb:.0f} MB")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", "scale=-2:480", "-c:v", "libx264", "-preset", "medium",
                    "-b:v", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{2 * kbps}k", "-c:a", "aac", "-b:a", "64k", "-ac", "1",
                    "-movflags", "+faststart", str(dest)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--id", required=True, help="short name used for the files, e.g. pmqs-2024")
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--source", default="", help="credit shown under the video (who published it, date)")
    ap.add_argument("--lang", choices=("fr", "en"), required=True)
    ap.add_argument("--speakers", required=True, help='names by order of first appearance, comma-separated; * marks a moderator')
    ap.add_argument("--n-speakers", type=int, help="number of voices (default: the number of names)")
    ap.add_argument("--fix", action="append", default=[], help='force a speaker over a time range in seconds: "120-145.5=Name"')
    ap.add_argument("--asr-model", default="large-v3-turbo")
    ap.add_argument("--max-mb", type=float, default=95)
    ap.add_argument("--out", type=Path, default=Path("site/debates"))
    ap.add_argument("--no-video", action="store_true", help="do not copy or re-encode the video")
    ap.add_argument("--diar", choices=("ecapa", "pyannote"), default="ecapa",
                    help="who speaks: speechbrain ECAPA (no account) or pyannote community-1 (Hugging Face token, terms accepted)")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", a.id):
        sys.exit("--id: lower-case letters, digits and hyphens only.")
    names = [x.strip() for x in a.speakers.split(",") if x.strip()]
    mods = {x.rstrip("*").strip() for x in names if x.endswith("*")}
    names = [x.rstrip("*").strip() for x in names]
    n = a.n_speakers or len(names)
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / ".cache" / f"{a.id}.json"
    cache.parent.mkdir(exist_ok=True)

    key = {"video": a.video.name, "size": a.video.stat().st_size, "lang": a.lang, "asr": a.asr_model, "n": n, "diar": a.diar}
    c = json.loads(cache.read_text()) if cache.exists() else {}
    if c.get("key") == key:
        print("1-2. transcript and voices: from the cache")
        words = c["words"]
    else:
        ck = c.get("key", {})
        if ck.get("asr") == a.asr_model and ck.get("size") == key["size"] and ck.get("lang") == a.lang:
            print("1. speech-to-text: from the cache")
            words = [{k: w[k] for k in ("w", "t0", "t1")} for w in c["words"]]
        else:
            print(f"1. speech-to-text ({a.asr_model})")
            words = transcribe(a.video, a.lang, a.asr_model)
        if not words:
            sys.exit("No speech recognised.")
        print(f"2. voices ({n}, {a.diar})")
        voices = diarize_pyannote(a.video, words, n) if a.diar == "pyannote" else diarize(audio(a.video), words, n)
        for w, v in zip(words, voices):
            w["voice"] = v
        cache.write_text(json.dumps({"key": key, "words": words}, ensure_ascii=False))
    duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(a.video)],
                                    capture_output=True, text=True, check=True).stdout.strip())

    for w in words:
        w["spk"] = names[w["voice"]] if w["voice"] < len(names) else f"Speaker {w['voice'] + 1}"
    for f in a.fix:
        m = re.fullmatch(r"\s*([\d.]+)\s*-\s*([\d.]+)\s*=\s*(.+?)\s*", f)
        if not m:
            sys.exit(f'--fix "{f}": expected "t0-t1=Name".')
        for w in words:
            if float(m.group(1)) <= (w["t0"] + w["t1"]) / 2 <= float(m.group(2)):
                w["spk"] = m.group(3)
    segs = segments(words, names)
    seen: dict[str, dict] = {}
    for g in segs:
        s = seen.setdefault(g["spk"], {"first": g["t0"], "secs": 0.0, "text": ""})
        s["secs"] += g["t1"] - g["t0"]
        if len(s["text"]) < 160:
            s["text"] += " " + g["text"]
    print("Speakers (check the names; reorder --speakers and run again if they are swapped):")
    for name, s in seen.items():
        print(f"  {name:<24} first at {s['first'] // 60:.0f}:{s['first'] % 60:02.0f}, {s['secs'] / 60:.1f} min · “{s['text'].strip()[:150]}…”")

    print(f"3. tone and emotion of the text ({models_local.device()})")
    miss = models_local.missing()
    if miss:
        sys.exit("Missing packages: " + ", ".join(miss))
    wins = windows(segs)
    scores = []
    for i in range(0, len(wins), 32):
        scores += models_local.score([w["text"] for w in wins[i:i + 32]], a.lang)
        print(f"\r  {min(i + 32, len(wins))} of {len(wins)} windows", end="", flush=True)
    print()
    for w, sc in zip(wins, scores):
        w.update(n=len(w["text"].split()), v=round(sc["v"], 4), a=round(sc["a"], 4), emotion=sc["emotion"])
        del w["text"]

    out = {"format": "debate-heat-v1", "id": a.id, "title": a.title, "source": a.source, "lang": a.lang, "duration": round(duration, 1),
           "speakers": [{"name": s, "role": "moderator" if s in mods else "speaker"} for s in seen],
           "models": {"speech-to-text": f"Whisper {a.asr_model}", "voices": "pyannote/speaker-diarization-community-1" if a.diar == "pyannote" else "speechbrain/spkrec-ecapa-voxceleb",
                      **models_local.MODELS},
           "segments": segs, "windows": wins}
    (a.out / f"{a.id}.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    if not a.no_video:
        video(a.video, a.out / f"{a.id}.mp4", a.max_mb, duration)
    idx = a.out / "index.json"
    lst = [d for d in (json.loads(idx.read_text()) if idx.exists() else []) if d.get("id") != a.id]
    lst.append({"id": a.id, "title": a.title, "subtitle": a.subtitle, "minutes": max(1, round(duration / 60)), "lang": a.lang,
                "video": f"debates/{a.id}.mp4", "analysis": f"debates/{a.id}.json"})
    idx.write_text(json.dumps(lst, ensure_ascii=False, indent=1))
    print(f"Wrote {a.out / (a.id + '.json')} ({len(segs)} segments, {len(wins)} windows) and {idx} ({len(lst)} debates).")


if __name__ == "__main__":
    main()
