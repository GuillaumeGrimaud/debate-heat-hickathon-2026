# Debate Heat · Emotion in parliamentary speech without labels

**Hi!ckathon #7 (Hi! PARIS, "AI & Democracy"), 27–30 November 2026 · Team 19**

[Project page](https://guillaumegrimaud.github.io/debate-heat-hickathon-2026/) ·
[Debate Heat live demo](https://guillaumegrimaud.github.io/debate-heat-hickathon-2026/debate-heat/) ·
[Scientific paper (PDF)](submission/scientific_paper.pdf) ·
[White paper (PDF)](submission/white_paper.pdf) ·
[Pitch video](submission/pitch_video.mp4)

![Debate Heat](docs/static/images/app_screenshot.jpg)

This repository is my personal copy of our team's final submission, with the code behind it.
The team agreed that each member can keep, improve and publish the final work. Below I state
what I built and what my teammates built.

## The challenge

- **Task 1 (leaderboard).** Predict the **valence** (pleasant vs. unpleasant) and **arousal** (calm vs. activated)
  of 372,812 speeches from four parliaments: French Assemblée nationale and Sénat, UK House of Commons, US Congress.
  There is **no training label**: 869,896 unlabelled training speeches (1988–2026), plus 438,394 Italian speeches.
  The metric is **Lin's concordance correlation coefficient (CCC)**, which penalises a wrong mean or spread as well as a wrong ranking.
  The rules banned pretrained models and AutoML for this task.
- **Task 2 (innovation).** Build something useful for democracy on top of the model.
  We built **Debate Heat**, a thermometer for televised debates.

**Result:** final hidden-label leaderboard CCC of **0.51 (valence)** and **0.67 (arousal)**, up from 0.30 / 0.23 at the first submission.

## Architecture

```mermaid
flowchart LR
    subgraph T1["Task 1: score every speech, no labels"]
        D[1.3M unlabelled speeches<br/>EN / FR / IT] --> R[Rules + seed words<br/>weak labels]
        R --> L[Lexical students<br/>ridge, fastText SemAxis]
        D --> E[RoBERTa-base trained from scratch<br/>MLM, then pseudo-labels]
        L --> B[Per-parliament z-score blend<br/>calibrated for CCC]
        E --> B
    end
    subgraph T2["Task 2: Debate Heat"]
        V[Debate video] --> S[Speech-to-text<br/>who speaks, when]
        S --> W[Words: valence / arousal<br/>ranked against 1.3M speeches]
        V --> P[Voice: loudness, pitch, pace]
        S --> O[Overlapping speech]
        W --> H[Temperature, reliability,<br/>20-second rule]
        P --> H
        O --> H
    end
    B -. "any valence/arousal model plugs in" .-> W
```

## Who did what

| Member | Main contributions |
|---|---|
| **Guillaume Grimaud** (me) | **Product idea and pitch**: Debate Heat as a tool for debate moderators, the pitch, and the filmed re-enactment of a debate for the video. Weak-supervision model for Task 1 (see below). First version of the Debate Heat platform: architecture, scoring engine, in-browser transcription, Analyze / Demo / Method pages, reliability and duration rules. Comparison of the four parliaments. |
| Jérémy Doumeng | Team workflow and GPU cluster pipeline. Transformer encoder trained from scratch and final Task 1 blend ([parliament-va-encoder](https://github.com/jeremydoumeng/parliament-va-encoder)). LLM annotation experiments. |
| Raphaël Craipeau | NRC × TF-IDF text model. Final version of Debate Heat: offline video pipeline (WhisperX, pyannote), voice and overlap signals, combined intensity index, hosting ([debate-heat](https://github.com/raphaelcraipeau/debate-heat)). |
| Thomas Garabédian | "Affective intelligence" lexicons V1–V4. The V4 lexicon is the words signal of the first Debate Heat version. Valence experiments and audit of the rules. |
| Máté Gábor Seidl | Scientific paper, white paper, project page, business proposal, CCC submission pipeline, exploratory data analysis. |
| Alexandre Kok | Task 1 model development and training. Contributed to the scientific paper. |

Debate Heat was built in two stages. I wrote the first platform. Raphaël and I then iterated on it together
from his computer, which is why the final commits are his.

## My work in detail

### 1. Product: from a score to a tool for moderators

The Task 1 model gives a valence and an arousal score per speech. The idea I brought to the team was to turn it into a tool
for the **moderator of a televised debate**: a live thermometer that shows when an exchange overheats, who drives it and with which words.
Design principles I set:

- **The tool suggests, the moderator decides.** No censorship, no rewording, no automatic cut-off.
- **No alert without reliable data.** Short replies are too noisy, so nothing is flagged below a reliability threshold.
- **A duration rule.** An exchange is flagged only if the heat lasts about 20 seconds, so a single sharp word does not trigger it.

I also built the pitch around this use case, and wrote and filmed with the team a re-enacted debate
(two candidates and a moderator) that Debate Heat analyses in the [pitch video](submission/pitch_video.mp4).

### 2. Task 1: weak supervision without labels — [`task1-model/weak-supervision/`](task1-model/weak-supervision/)

There is no `y_train`, so I built labels from the provided lexical measure and trained models that must recover them
**without seeing the columns used to build them**.

- **Noise model.** The NRC mean of a speech with *n* lexicon words carries only about n/(n+110) of signal for valence
  and n/(n+63) for arousal (Sénat, weighted regression of residual variance on 1/n).
- **Leakage audits.** Two leaks invalidated my first empirical-Bayes numbers: (1) features computed from the speech's own words,
  (2) a weekly context feature with a daily split. After fixing both (split grouped by week, checked by assertion), denoising
  no longer beat the raw measure. The robust gain came from **rescaling for CCC**. Both failures are documented in the lab notes.
- **Pseudo-label text model** (TF-IDF + dense features, no `nrc_*` or `ctx_*` input, Sénat, unseen weeks):
  CCC 0.788 (valence) / 0.816 (arousal) for ridge; out-of-fold CCC recalibration raised the length-weighted ensemble
  from 0.749 / 0.732 to 0.799 / 0.786.
- **Transfer.** A model on the English translation features only reaches CCC 0.65 (valence) on Italian, a language never seen in training.
  Features computed on the original text do not transfer across languages.

These scores measure agreement with our own weak labels, not with the hidden target. The leaderboard is the only true test.

### 3. Task 2: the Debate Heat platform — [`debate-heat/`](debate-heat/)

- `emotion_audit/`: Python engine and site generator. It scores text with any valence/arousal model, ranks every passage
  against 25,000 parliamentary speeches per source, and generates the static site.
- `emotion_audit/web/`: the browser app. Whisper runs **in the browser**: no server, and the video never leaves the user's computer.
  It shows a live temperature per speaker and flags an exchange only when the data is reliable **and** the heat lasts 20 seconds.
  The tool suggests; the moderator decides.
- `experimental-voice-llm/`: my offline scoring of the showcase debates by voice emotion (wav2vec2) and a local 7B LLM rating each reply in context.
- `video-pipeline/`: Raphaël's offline pipeline used in the final version (WhisperX, pyannote, prosody, combined index).

### 4. Comparing parliaments — [`parliament-comparison/`](parliament-comparison/)

A finding is kept only if **three independently built instruments agree on its sign**.

- The French Sénat is less activated than the Assemblée nationale: −0.12 to −0.19 SD, same sign in every year from 2007 to 2024.
  The gap is mostly **compositional**: it sits in procedural speeches (amendments, chair), which are 1.7 to 3.7 times more frequent in the Sénat.
- Arousal in the House of Commons rose gradually from 1988 to 2019 (+0.05 to +0.10 SD per decade), not concentrated around Brexit.
- Negative result: the instruments disagree on valence (Spearman 0.07 to 0.56 across parliaments), so no valence ranking of parliaments is defensible.

Report (French) and tables in [`parliament-comparison/results/`](parliament-comparison/results/).

## Repository layout

| Path | Content | Authors |
|---|---|---|
| `submission/` | Final deliverables as submitted: scientific paper, white paper, pitch video | Team 19 |
| `docs/` | Project page (GitHub Pages) and the final Debate Heat site (`docs/debate-heat/`) | Máté (page), Raphaël and Guillaume (site) |
| `task1-model/encoder/` | Final Task 1 model: encoder trained from scratch and blend | Jérémy |
| `task1-model/weak-supervision/` | Weak-supervision track, lab notes (French) | Guillaume |
| `debate-heat/` | Platform source, video pipelines | Guillaume, Raphaël |
| `parliament-comparison/` | Scripts, tables, figures, report (French) | Guillaume |

## Notes

- **No competition data is included.** The speeches and features stay with the organisers, as the rules require.
  Scripts expect them in a local `data/` folder, and some paths still follow the original team repository layout.
- Pretrained models (Whisper, WhisperX, pyannote, wav2vec2, the 7B LLM) were used **only in Task 2**, under an exemption granted by the organisers.
- The NRC VAD lexicon is not redistributed. The debate excerpts in `docs/debate-heat/videos/` belong to their broadcasters
  and are shown for research and illustration.
- Lab notes are in French; code and comments are in English.
