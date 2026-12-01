"""Fine scoring of a suggested debate, done once on the team's Mac (innovation task only, never the leaderboard).

    .venv-models/bin/python tools/finescore_debate.py site/debates/<id>.json suggested_videos/<video>.mp4

Reads the analysis written by tools/precompute_debate.py (segments with speakers, scoring windows) and replaces
the score of every window by the fusion of two readings:

  voice   audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim: arousal of the speech itself (how agitated the
          voice is), on the window's sound. Arousal a_v in about 0.2..0.8, brought to 0..100 by VOICE_LO/HI.
  text    a local LLM (LLM_ID, 4-bit, MLX), temperature 0, with the fixed grid of PROMPT below: each window is read
          with the three windows before it, and given heat (0..100, how confrontational the exchange is) and
          tone (0..100, hostile to warm). The grid tells it that a grave subject said calmly is not heated.

  intensity = W_TEXT x heat + (1 - W_TEXT) x voice        tone = LLM tone
  The page computes temperature = intensity + 0.3 x (50 - tone), per speaker and over the last 30 s.

Window fields written: v = tone / 100, a = 0.35 + 0.45 x intensity / 100 (the page maps a with FUSION.lo/hi), plus
the components (heat, tone, voice_arousal, voice_valence) for transparency. Only these scores are published.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

SR = 16000
LLM_ID = "mlx-community/Qwen2.5-7B-Instruct-4bit"
VOICE_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
VOICE_LO, VOICE_HI = 0.45, 0.95   # fixed for all debates; studio speech sits around 0.5-0.9
W_TEXT = 0.6
CONTEXT = 3

PROMPT = """You rate one passage of a recorded political debate. You are given the passages just before it, for context.
Rate ONLY the passage marked >>>, on two fixed scales, and answer with JSON only: {{"heat": <0-100>, "tone": <0-100>}}.

heat = how heated and confrontational the exchange is in this passage (not how serious the subject is):
  0   calm exposition, procedure, thanks
  25  firm disagreement, stated politely
  50  pointed criticism of the opponent, sarcasm
  75  direct accusation (lying, incompetence), interrupting, talking over, "let me finish"
  100 shouting, insults, personal attacks
  A grave or sad subject (violence, death, illness, crisis) described calmly and factually stays low.

tone = attitude towards the people addressed:
  0   hostile, contemptuous   25 critical, negative   50 neutral   75 constructive, positive   100 warm, praising

Language of the debate: {lang}. Context:
{context}
>>> {speaker}: {text}"""


def audio(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def voice_model():
    import torch
    import torch.nn as nn
    from transformers import Wav2Vec2Processor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):   # model card of audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, x):
            h = self.wav2vec2(x)[0].mean(dim=1)
            return self.classifier(h)

    return Wav2Vec2Processor.from_pretrained(VOICE_ID), EmotionModel.from_pretrained(VOICE_ID).eval()


def voice_scores(wav: np.ndarray, wins: list[dict]) -> None:
    import torch

    proc, model = voice_model()
    for w in wins:
        seg = wav[int(w["t0"] * SR):int(w["t1"] * SR)]
        if len(seg) < SR // 2:
            w["voice_arousal"] = w["voice_valence"] = None
            continue
        x = proc(seg, sampling_rate=SR, return_tensors="pt").input_values
        with torch.inference_mode():
            a, d, v = model(x)[0].float().numpy()      # model card order: arousal, dominance, valence
        w["voice_arousal"], w["voice_valence"] = round(float(a), 4), round(float(v), 4)
    del model


def llm_scores(wins: list[dict], lang: str) -> None:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(LLM_ID)
    greedy = make_sampler(temp=0.0)
    for i, w in enumerate(wins):
        ctx = "\n".join(f"{p['spk']}: {p['text']}" for p in wins[max(0, i - CONTEXT):i]) or "(start of the excerpt)"
        msg = PROMPT.format(lang="French" if lang == "fr" else "English", context=ctx, speaker=w["spk"], text=w["text"])
        prompt = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt=prompt, max_tokens=30, sampler=greedy)
        m = re.search(r'"heat"\s*:\s*(\d+).*?"tone"\s*:\s*(\d+)', out, re.S)
        w["heat"], w["tone"] = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        print(f"\r  LLM {i + 1} of {len(wins)}", end="", flush=True)
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("analysis", type=Path)
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument("--fuse-only", action="store_true", help="recompute the fusion from the stored components")
    a = ap.parse_args()
    d = json.loads(a.analysis.read_text())
    if a.fuse_only:
        return fuse(a, d)
    segs = d["segments"]
    for w in d["windows"]:           # the window text is rebuilt from its segments (precompute drops it)
        w["text"] = " ".join(g["text"] for g in segs if g["spk"] == w["spk"] and g["t0"] >= w["t0"] - 1e-6 and g["t1"] <= w["t1"] + 1e-6)
        w["text"] = re.sub(r"\s+'", "'", w["text"])
    print(f"{a.analysis.name}: {len(d['windows'])} windows")
    voice_scores(audio(a.video), d["windows"])
    llm_scores(d["windows"], d["lang"])
    for w in d["windows"]:
        del w["text"]
    fuse(a, d)


def fuse(a, d) -> None:
    for w in d["windows"]:
        va = w.get("voice_arousal")
        voice = None if va is None else 100 * float(np.clip((va - VOICE_LO) / (VOICE_HI - VOICE_LO), 0, 1))
        heat, tone = w.get("heat"), w.get("tone")
        if heat is None and voice is None:
            w["v"] = w["a"] = None
            continue
        inten = heat if voice is None else voice if heat is None else W_TEXT * heat + (1 - W_TEXT) * voice
        w["voice"] = None if voice is None else round(voice, 1)
        w["intensity"] = round(inten, 1)
        w["v"] = round((50 if tone is None else tone) / 100, 4)
        w["a"] = round(0.35 + 0.45 * inten / 100, 4)
        w["emotion"] = None
    d["models"] = {**{k: v for k, v in d["models"].items() if k in ("speech-to-text", "voices")},
                   "voice": VOICE_ID, "text (in context)": f"{LLM_ID} (MLX, temperature 0)"}
    d["scoring"] = {"intensity": f"{W_TEXT} x LLM heat + {1 - W_TEXT:.1f} x voice arousal ({VOICE_LO}->0, {VOICE_HI}->100)",
                    "tone": "LLM tone", "context_windows": CONTEXT, "prompt": PROMPT}
    a.analysis.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    for w in d["windows"]:
        t = w.get("intensity", 0) + 0.3 * (50 - 100 * (w.get("v") or .5))
        print(f"  {w['t0']:6.1f} {w['spk'][:16]:<16} heat {w.get('heat')!s:>4} voice {w.get('voice')!s:>5} tone {w.get('tone')!s:>4} -> T {t:5.1f}")


if __name__ == "__main__":
    main()
