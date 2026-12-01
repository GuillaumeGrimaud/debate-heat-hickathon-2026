# Debate Heat

**Live: https://debate-heat.craipeau.site**

How heated is a televised debate? Debate Heat plays a recorded debate as if it were live and shows,
second by second, the temperature of the exchange, who drives it and which words.

Built during the Hi!ckathon 2026 (Hi! PARIS), task 2, on top of the team's work on emotion in
1.3 million parliamentary speeches (team repository: [jeremydoumeng/parliament-va-encoder](https://github.com/jeremydoumeng/parliament-va-encoder)).

## How it works

- **Who said what, when**: WhisperX transcribes and aligns every word; pyannote.audio tells the voices apart and finds overlapping speech. Debates are processed beforehand, on CPU.
- **Three signals, one intensity**: words (NRC emotion lexicon weighted by TF-IDF, ranked among parliamentary speeches, 40 %), voice (loudness, pitch and pace against the speaker's own usual level, 45 %), overlap (people talking over each other, 15 %).
- **Temperature** = intensity + 0.3 × (50 − tone), with a reliability score and a 20-second duration rule before anything is flagged.

Weights are design choices, not fitted on labelled debates. Details, ethical safeguards and known biases are on the site's *Method and biases* page.

This repository holds the static site only (HTML, JavaScript, precomputed analyses and the video excerpts).
The video excerpts belong to their broadcasters and are used for research and illustration. The team's debate on the
*A tool for democracy* page is fictional, and its readings are amplified for the illustration.
