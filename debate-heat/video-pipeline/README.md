# Debate Heat : préparer les vidéos de la page Analyze

La page Analyze du site présente trois débats **déjà traités**, joués « comme en direct » (la courbe ne dépasse
jamais la tête de lecture). Le traitement se fait ici, hors ligne, sur un ordinateur de l'équipe.

| Étape | Outil | Sortie (dans `outputs/debate_heat/<id>/`, non suivi par git) |
|---|---|---|
| Transcription + alignement mot à mot | WhisperX (modèle pré-entraîné : dérogation Tâche 2 seulement) | `asr.json` |
| Qui parle, chevauchements | pyannote.audio `speaker-diarization-community-1` (idem) | `diarization.json` |
| Voix : volume, hauteur | librosa (pYIN), aucun modèle | `prosody.npz` |
| Indice combiné | `heat_index.py` + modèle NRC-TF-IDF de rc | `site/data/videos/<id>.json` (suivi par git) |

La vidéo est copiée dans `site/videos/` (ignoré par git : trop lourd).

## Installation (une fois)

Python 3.12 (torch ne gère pas encore 3.15), dans un environnement à part, hors du dépôt :

```powershell
py -3.12 -m venv "$HOME\Documents\Hackathon\debate_heat_env"
& "$HOME\Documents\Hackathon\debate_heat_env\Scripts\python.exe" -m pip install -r tools/debate_heat/requirements.txt
```

ffmpeg doit être dans le PATH (`winget install Gyan.FFmpeg`).

**pyannote demande un jeton Hugging Face** :
1. créer un compte sur huggingface.co, puis un jeton en lecture (Settings → Access Tokens) ;
2. accepter les conditions du modèle sur la page `pyannote/speaker-diarization-community-1` ;
3. avant de lancer le script : `$env:HF_TOKEN = "<le jeton>"`. **Ne jamais mettre le jeton dans git.**

**Le modèle NRC-TF-IDF** n'est pas dans le dépôt : le lexique NRC VAD est réservé à un usage non commercial
et ne doit pas être redistribué. Le script l'importe depuis le projet de rc
(`~/Documents/Hackathon/Projet attaque thermometre`, ou `--nrc-project`, ou la variable `NRC_PROJECT`).
Le site ne reçoit que des notes et l'effet de quelques mots par passage, pas le lexique.

`reference_nrc_windows.json` (suivi) contient les quantiles parlementaires des notes NRC-TF-IDF sur des
fenêtres de 10 à 120 mots consécutifs (`build_reference.py`, une minute).

## Traiter une vidéo

```powershell
$py = "$HOME\Documents\Hackathon\debate_heat_env\Scripts\python.exe"
$py tools/debate_heat/process_video.py chemin\video.mp4 --id an-qag-2026-11 --title "Questions au Gouvernement" --source "Assemblée nationale, 25/11/2026" --lang fr --speakers 4
```

Durée mesurée sur un i7-1255U sans carte graphique : 3 min 17 pour 2 min d'audio de test, dont environ
1 min de téléchargement des modèles la première fois. Compter plusieurs minutes par minute de vidéo pour
une vraie séance (pyannote non mesuré, faute de jeton).

Puis écouter la vidéo, et **nommer les voix** (réindexe en quelques secondes, sans refaire la transcription) :

```powershell
$py tools/debate_heat/process_video.py --id an-qag-2026-11 --names "SPEAKER_00=Président de séance,SPEAKER_01=Mme X" --mods "Président de séance"
```

Les noms sont gardés dans `outputs/debate_heat/<id>/names.json`. Le modérateur ou le président de séance
(`--mods`) ne déclenche pas d'alerte et ne compte pas dans les « échanges hachés ».

Enfin, reconstruire le site :
`python -m emotion_audit.site --platform-model site/model/tg_v4.json --platform-reference site/model/reference_tg_v4.json --out site`.

## Réglages de l'indice

En tête de `heat_index.py` : poids (mots 40 %, voix 45 %, chevauchement 15 %), fenêtres, échelles.
Ce sont des choix, pas des valeurs ajustées. Changer un réglage puis relancer avec `--id` seul : seul
l'indice est recalculé.
