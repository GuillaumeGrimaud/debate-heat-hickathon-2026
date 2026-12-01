# emotion_audit : vérificateur d'affirmations sur l'émotionalité parlementaire

Tâche 2 du Hi!ckathon (pistes *Comparing Parliaments* et *Robust & Explainable Emotionality*).
Le moteur ne dépend d'**aucun modèle** : il audite les scores de n'importe quel modèle de valence et d'arousal.

## Entrées
- **Table de scores** (obligatoire) : `split, id, valence, arousal`. Elle peut venir de n'importe quel modèle.
- **Fonction de notation** (facultative) : `module:fonction(textes, langue) -> array (n, 2)`.
  Elle permet de renoter des textes modifiés, donc d'évaluer le placebo et le bruit d'entrée.
- Les métadonnées, communes à tous les modèles, sont produites à partir des CSV fournis par `python -m emotion_audit.data`.

## Épreuves et verdicts
Voir la docstring de `trials.py`, et la section « Méthode » de la page web. En bref :
- **Épreuves** : comparabilité, contrôles, stabilité, placebo, composition, bruit d'entrée.
- **Référence** : la colonne NRC fournie, pour information seulement.
- **Verdicts** : certifiée, fragile, non établie, réfutée, non identifiable.

## Explication
Elle ne dépend pas non plus du modèle :
- **Substitut lexical** : une ridge sur les fréquences de mots, puis une décomposition de l'écart mot par mot. La fidélité du substitut est rapportée.
- **Décomposition d'Oaxaca-Blinder** de l'écart par composition.

## Commandes
```bash
python -m emotion_audit.data --data data --out outputs/audit                      # une fois
python -m emotion_audit.run --atlas --windows --resume --meta outputs/audit --scores scores.parquet \
    --name modele_final [--scorer pkg.module:score] [--cross-lingual]
python -m emotion_audit.factors --build --data data --meta outputs/audit           # une fois : mesures compagnes + thèmes
python -m emotion_audit.factors --meta outputs/audit --scores scores.parquet --results outputs/audit/results --name modele_final
python -m emotion_audit.site --results outputs/audit/results --scorers modele_final \
    --label modele_final="Modèle final" --out site
```

- `--atlas` ajoute toutes les paires de parlements et toutes les tendances ; `--windows` ajoute chaque paire par tranche de 5 ans (1988-92, …, 2023-27).
- `--resume` reprend un calcul interrompu sans refaire les affirmations déjà écrites.
- Durée : quelques minutes en table seule ; environ 25 s par affirmation avec `--scorer` (placebo et bruit renotent 8 000 discours par groupe).

## Facteurs (mesures compagnes du dataset)
`factors.py` décompose chaque écart (B moins A) et chaque tendance (pente par décennie) en contributions par famille de mesures compagnes : longueur et structure, ponctuation, interaction en séance, pronoms, posture argumentative, thème (densité des 10 thèmes de `dictionnaire_thematiques_parlement.xlsx`, copiés dans `themes.json`) et procédure. C'est une décomposition d'Oaxaca-Blinder à coefficients communs, avec une ridge légère sur mesures standardisées.
Le lexique affectif (NRC VAD, ctx_*, cadrage positif et négatif) est ajouté dans un second modèle : il sert de contrôle de cohérence, pas d'explication. GloVe et les projections TF-IDF sont exclus. Les libellés viennent de `Features_dictionary_EN_FR.xlsx` (`measures_fr.json`).

## Site statique
`emotion_audit.site` assemble les pages de `web/pages/` dans un gabarit commun et écrit les résultats dans `site/data/`.
Le site n'exécute aucun calcul : il lit les certificats précalculés. Pages :
- **Accueil** : la question, les constats principaux, le décompte des verdicts.
- **Vérificateur** : composer une affirmation (groupes, sens, dimension, période) et lire son certificat. Une période non précalculée affiche la commande qui la vérifie.
- **Atlas** : la matrice de toutes les paires, les tranches de 5 ans, les tendances.
- **Méthode et biais** et **Reproduire**.

Pour GitHub Pages : publier le dossier `site/` (il contient `.nojekyll`).

L'instrument provisoire utilisé en attendant le modèle final est le lexique tg V4 (`adapters/tg_v4.py`).
Il demande les variables `TG_CODE` et `TG_RUNS`.
