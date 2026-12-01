---
# En-tête lu par tools/update_knowledge.py -> docs/KNOWLEDGE.md. Obligatoire.
auteur: gg
date: 2026-11-27
branche: gg/score-non-supervise
statut: en-cours
runs: [local_gg_20261127-222934_senat-eb]
enseignements:
  - axe: donnees
    verdict: marche
    texte: "Train (869 896 lignes) et test (372 812) ont la même distribution : 4 sources équilibrées (25 % chacune), mêmes plages de dates ; le split semble aléatoire. 0,9 % des textes n'ont aucun mot du lexique NRC (nrc_V_mean = nrc_A_mean = 0,5 par défaut)."
  - axe: donnees
    verdict: marche
    texte: "Analyse des liens (Spearman, clustering hiérarchique, |rho| ≥ 0,85) : 214 → 177 features ; 4 features constantes (applause/laughter/interruption cues) ; doublons forts entre familles native_/en_/style (questions, exclamations, pronoms, longueur ≈ nrc_hit_count_log, rho 0,98)."
  - axe: donnees
    verdict: marche
    texte: "La moyenne NRC est une mesure très bruitée pour les textes courts : fiabilité estimée (variance vraie / variance observée) 0,25 pour la valence et 0,31 pour l'arousal (échantillon 100k)."
  - axe: approche
    verdict: echec
    texte: "FUITE — chiffres invalides : Bayes empirique (mesure NRC + a priori contextuel HistGBR, pondération par précision) : sur textes longs dégradés à 10 mots, RMSE valence 0,049 (brut) → 0,024 (a priori source) → 0,014 (a priori contexte) ; arousal 0,041 → 0,018 → 0,012 (100k lignes). Pas encore de score leaderboard."
  - axe: donnees
    verdict: echec
    texte: "FUITE — les features glove_mean_* (et de style) sont calculées sur les mots du discours lui-même : sur un texte court, l'a priori reproduit le bruit de la mesure, ce qui viole l'hypothèse du Bayes empirique. Chiffres d'origine : les features glove_mean_* portent l'essentiel de l'a priori : part de variance entre discours expliquée au-delà de la source 0,92 (V) / 0,82 (A) avec GloVe contre 0,57 / 0,38 sans."
  - axe: donnees
    verdict: marche
    texte: "Nettoyage (scripts/gg_clean_text.py) : 186 996 doublons de texte (Sénat 36 %, Assemblée 25 %, UK 4 %, US 11 % après retrait du nom de l'orateur) et 3 336 textes de remplissage « disponible uniquement en vidéo » dans le train, contre seulement 7 dans le test ; exclus de l'apprentissage de l'a priori (gain faible : RMSE@10 mots A 0,0117 → 0,0116)."
  - axe: approche
    verdict: echec
    texte: "FUITE — chiffres invalides : Sénat seul (217 474 train / 93 203 test, 2 min) : la moyenne NRC brute est peu fiable (fiabilité 0,12 en valence, 0,24 en arousal) ; Bayes empirique RMSE@10 mots V 0,046 → 0,0131, A 0,039 → 0,0113 ; corrélation brut / débruité sur le test 0,86 (V) et 0,85 (A). Pas encore de score leaderboard."
  - axe: approche
    verdict: echec
    texte: "FUITE — CCC 0,73 / 0,76 surestimés (l'a priori voyait les features du texte long complet). Métrique officielle = CCC de Lin. Auto-vérification Sénat (discours longs dégradés à une longueur tirée de la distribution réelle) : CCC valence 0,25 (brut) → 0,73 (Bayes empirique contexte), arousal 0,25 → 0,76 ; recalibrer moyenne/écart-type n'aide pas sur ce test (0,66 / 0,73 avec σ vrai, 0,45 / 0,50 avec σ observé), à trancher au leaderboard."
  - axe: approche
    verdict: mitige
    texte: "Sans fuite (scripts/gg_senat_eb.py : split groupé par jour de séance, a priori = moyenne leave-one-out des autres discours du jour/semaine + date + longueur, modèle de bruit appris sur fit) : sur 40 160 discours de validation, CCC vs niveau vrai V 0,40 (brut) → 0,50 (brut recalibré) → 0,51 (Bayes empirique recalibré) ; A 0,48 → 0,56 → 0,50. Le débruitage n'apporte quasiment rien (corrélation V 0,503 → 0,510, A 0,559 → 0,496) ; le gain vient de la recalibration de l'échelle."
  - axe: approche
    verdict: echec
    texte: "2e fuite trouvée : split groupé par jour mais contexte calculé à la semaine, donc les features des lignes d'entraînement contenaient les nrc_*_mean (= cible proxy) des lignes de validation de la même semaine. Split groupé par semaine : corrélation de l'a priori V 0,44 → 0,34, A 0,35 → 0,18 ; CCC val V brut recalibré 0,468 vs Bayes empirique recalibré 0,462, A 0,525 vs 0,454 → le débruitage ne bat plus le brut recalibré."
  - axe: modele
    verdict: marche
    texte: "Labels créés par nous (nrc_*_mean si ≥ 10 mots du lexique, poids n/(n+k)) + modèle texte sans aucune entrée nrc_*/ctx_* (scripts/gg_senat_pseudolabel.py, Sénat, split par semaine, 28 440 discours de validation) : CCC val ridge TF-IDF+dense V 0,788 / A 0,816, HistGBR dense V 0,711 / A 0,736, moyenne des deux V 0,761 / A 0,788 ; prédictions sous-dispersées (σ 0,022 contre 0,031 pour les labels en valence)."
  - axe: donnees
    verdict: marche
    texte: "Sénat : seulement 0,1 % des textes du test existent mot pour mot dans le train (dédoublonnage train/test par les organisateurs), alors que 100 % des dates du test sont dans le train ; 25 % du test a 1-3 mots du lexique (11 % du train dédoublonné) : ce sont les textes les plus émotionnels (σ valence 0,165 contre 0,033 pour ≥ 10 mots, 59 % avec « ! »)."
  - axe: modele
    verdict: marche
    texte: "Labels v2 (tous les discours avec ≥ 1 mot du lexique, repondération par tranche de longueur pour imiter le test) : CCC val pondéré comme le test, moyenne ridge+GBR V 0,749 / A 0,732 ; par tranche V 1-3 : 0,729 · 4-9 : 0,789 · ≥ 10 : 0,800 ; A 0,722 · 0,726 · 0,813 ; sur ≥ 10 mots, aussi bon qu'en v1 (0,761 / 0,788) alors que v1 n'avait jamais vu de texte court ; prédictions sous-dispersées (σ 0,042 contre 0,058 en valence)."
  - axe: approche
    verdict: marche
    texte: "Recalibration CCC sans fuite (moyenne/σ des prédictions hors pli sur l'entraînement, GroupKFold 3 par semaine, par tranche de longueur ; variante choisie hors pli) : CCC val Sénat pondéré V 0,749 → 0,799, A 0,732 → 0,786 ; par tranche V 0,791 / 0,817 / 0,821, A 0,783 / 0,773 / 0,831 ; σ des prédictions 0,042 → 0,058 (labels 0,058)."
  - axe: approche
    verdict: marche
    texte: "Modèle tout parlement (scripts/gg_universal.py, features de la traduction anglaise seulement : glove + en_*) : CCC Italie jamais vue V 0,651 (0,641 recalibré), A 0,417 → 0,517 recalibré ; langue mise de côté V 0,543, A 0,414 ; parlement mis de côté V 0,591, A 0,476 (Congrès US A 0,30)."
  - axe: donnees
    verdict: echec
    texte: "Les features calculées sur le texte original (style, native_*) ne transfèrent pas entre langues : meilleures quand on met de côté un parlement (V 0,600 contre 0,591) mais pires sur l'Italie (V 0,610 contre 0,651, A 0,385 contre 0,517) ; il faut choisir les features en mettant de côté une langue entière, pas seulement un parlement."
  - axe: approche
    verdict: en-cours
    texte: "Test local de scénarios (scripts/gg_ccc_scenarios.py, Sénat, 217 474 lignes, CCC moyen V/A) : soumettre nrc_*_mean donne 1,000 si la cible est la moyenne, 0,944 si c'est le milieu des quantiles q10/q90, 0,877 si c'est la médiane, 0,656 si c'est l'équilibre mots positifs/négatifs, 0,588 si c'est la moyenne recalibrée, 0,295 si c'est la moyenne débruitée ; c'est le candidat le plus robuste (moyenne des 6 scénarios 0,727 contre 0,67 pour midq et 0,645 pour la médiane)."
  - axe: donnees
    verdict: marche
    texte: "Dictionnaire (data/Features_dictionary_EN_FR.xlsx) : 342 colonnes décrites contre 214 dans x_train ; les 128 absentes sont tfidf_svd_00-63 et char_tfidf_svd_00-63 ; aucune définition de la cible ; nrc_* calculées sur le texte ANGLAIS (traduction pour FR), échelle [0,1], 0,5 par défaut sans mot reconnu."
  - axe: donnees
    verdict: marche
    texte: "Modèle de bruit Sénat appris (Var(obs − a priori) = τ² + s²/n, régression pondérée sur 20 tranches de n) : s² = 0,022 (V) / 0,015 (A), τ² = 0,00020 / 0,00023 → la mesure NRC d'un discours de n mots ne vaut que n/(n+110) (V) ou n/(n+63) (A) de signal ; le contexte de séance n'explique presque rien de la tonalité d'un discours."
---

# Score non supervisé de valence et d'arousal (Bayes empirique sur la mesure NRC) — Sénat

> **Périmètre (décision de gg, 2026-11-27) : Sénat français uniquement** (`source == "senat"`, train et test). Les autres parlements sont traités par d'autres membres de l'équipe. Les premiers essais sur toutes les sources sont conservés plus bas pour référence.

**Agent(s) utilisé(s) :** Claude Code, Claude Opus 5.5 (`claude-opus-5-5`)

## Hypothèse
On n'a pas de labels (`y_train` absent) et le règlement interdit les modèles pré-entraînés et la reconstruction de la cible depuis des sources externes. On travaille donc uniquement avec les features fournies.

La moyenne lexicale fournie (`nrc_V_mean`, `nrc_A_mean`) est une **mesure bruitée** du niveau émotionnel d'un discours : elle moyenne les n mots reconnus, et son bruit vaut environ s²/n. Les textes sont souvent courts (médiane d'environ 200 caractères), donc on peut réduire l'erreur en rapprochant chaque mesure d'un **a priori**. Celui-ci est prédit par les autres features : source, année, style, `glove_mean_*`, mais aucune feature `nrc_*` ni `ctx_*`. Le poids de chacun dépend de sa précision.

Cette piste diffère de `jd/baseline-xgb` (mode proxy) : on n'entraîne pas un modèle à recopier `nrc_*_mean`, on débruite la mesure.

## Changement
- `scripts/gg_prep_features.py` : convertit les CSV en parquet float32, sans le texte (95 s).
- `scripts/gg_feature_links.py` : calcule les corrélations de Spearman entre les 214 features, les regroupe par clustering hiérarchique et garde un représentant par groupe. Produit `scripts/gg_selected_features.txt` et `data/*_reduced.parquet`.
- `scripts/gg_clean_text.py` : marque les doublons (texte normalisé, nom d'orateur US retiré) et les textes de remplissage ; ils sont exclus de l'apprentissage, mais tout le test est prédit.
- `scripts/gg_unsup_score.py --source senat` : calcule les estimations et produit 3 soumissions (`outputs/gg_s1_raw.csv`, `gg_s2_source.csv`, `gg_s3_context.csv`).
  - Mesure : `nrc_<d>_mean`. Bruit : s²_source / n, avec n = expm1(`nrc_hit_count_log`) et s² la variance intra-discours poolée par source.
  - A priori : HistGradientBoostingRegressor entraîné sur 150k discours, pondérés par la fiabilité de leur mesure.
  - τ² (écart du niveau vrai à l'a priori) : estimé sur les discours longs (n ≥ 100) mis de côté. Si on l'estime sur tous les textes, il tombe à 0, car pour un texte de 2 ou 3 mots les features GloVe encodent ces mots et reproduisent le bruit de la mesure.
  - Auto-vérification sans label : on prend un discours long (valeur fiable), on simule un texte court de m mots en ajoutant un bruit de variance s²/m, puis on mesure la RMSE de chaque estimateur.

## Runs
Runs locaux (`runs/local_*`, non versionnés), chiffres recopiés ici.

| Run | Config clé | Résultat | Notes |
|---|---|---|---|
| feature-links 2026-11-27 21:45 | seuil 0,85, échantillon de 200k stratifié par source | 214 → 177 features | 38 s |
| unsup 100k, avec GloVe | 3 plis, τ² estimé sur textes longs | RMSE@10 mots : V 0,0140 · A 0,0119 | 7 min |
| unsup 100k, sans GloVe | idem | RMSE@10 mots : V 0,0189 · A 0,0145 | 3,7 min |
| unsup complet, toutes sources | a priori entraîné une seule fois sur 150k lignes, early stopping | RMSE@10 mots : V 0,0136 · A 0,0117 | 4 min 45 |
| idem + nettoyage | doublons et remplissages exclus | RMSE@10 mots : V 0,0136 · A 0,0116 | 3 min 40 |
| **Sénat seul** + nettoyage | `--source senat`, a priori sur 97k lignes | RMSE@10 mots : V 0,0131 · A 0,0113 ; RMSE@5 mots : V 0,064 → 0,0132 | 2 min |

## Résultat
Pas encore de score au leaderboard (HFactory pas encore ouvert). **Métrique officielle : CCC de Lin**, qui pénalise aussi les écarts de moyenne et de dispersion entre prédictions et cible.

| CCC, auto-vérification Sénat | brut (s1) | a priori Sénat (s2) | contexte (s3) | s3 recalé σ vrai (s4) | s3 recalé σ observé (s5) |
|---|---|---|---|---|---|
| Valence | 0,245 | 0,442 | **0,731** | 0,660 | 0,453 |
| Arousal | 0,252 | 0,467 | **0,764** | 0,733 | 0,503 |

Plan de soumission (2 à 3 des 10 essais) : s1 puis s3. Si s1 obtient un CCC proche de 1, c'est que la cible est essentiellement la moyenne NRC elle-même et que le débruitage ne sert à rien. Sinon on garde s3, puis on teste s4 pour la dispersion.
Fichiers Sénat prêts : `outputs/gg_s{1_raw,2_source,3_context}_senat.csv` (93 203 `id`, format de `y_test_zero.csv`). Le leaderboard attend les 372 812 `id` du test : il faudra fusionner ces prédictions avec celles des autres parlements.

## Reprise sans fuite (2026-11-27, `scripts/gg_senat_eb.py`)

**~~Résultats précédents (CCC 0,73 / 0,76, RMSE@10 mots 0,013)~~ invalides : il y avait une fuite.** Deux mécanismes :
1. L'a priori utilisait des features calculées sur les mots du discours lui-même (GloVe, style). Sur un texte court, il reproduisait donc le bruit de la mesure : erreurs corrélées, alors que le Bayes empirique suppose des erreurs indépendantes.
2. Le test sans labels dégradait la *mesure* des discours longs, mais l'a priori voyait toujours les features du texte long complet.

Fuites secondaires corrigées : la sélection des features était calculée sur tout le train, validation comprise ; le split était aléatoire et non groupé, donc un même débat pouvait se trouver des deux côtés.

**Nouveau protocole :**
- Split d'abord, groupé par jour de séance : 99 070 discours d'entraînement (2 411 jours) et 40 160 de validation (1 034 jours), sans aucun jour commun (vérifié par assertion).
- A priori sans aucune feature calculée sur les mots du discours : moyenne *leave-one-out* des autres discours du même jour et de la même semaine, calendrier, longueur. Ces moyennes n'utilisent que des entrées (`nrc_*_mean` des autres discours, train et test), jamais de label.
- Modèle de bruit appris sur l'entraînement seulement : a priori en validation croisée groupée par jour, puis régression pondérée de Var(résidu) sur 1/n.
- Évaluation sur des discours réels de toutes longueurs, sans simulation, par identités de moments : Cov(q, vrai) = Cov(q, obs) − E[c·bruit] et Var(vrai) = Var(obs) − E[bruit].
- Recalibration : moyenne et σ vrai estimés sur l'entraînement. Le modèle final est réentraîné sur tout le train avec les mêmes réglages.

| Validation (40 160 discours) | brut | brut recalibré | a priori seul | Bayes empirique | Bayes empirique recalibré |
|---|---|---|---|---|---|
| CCC valence | 0,404 | 0,503 | 0,271 | 0,366 | **0,510** |
| CCC arousal | 0,476 | **0,558** | 0,152 | 0,343 | 0,495 |
| corrélation valence | 0,503 | 0,503 | 0,441 | 0,510 | 0,510 |
| corrélation arousal | 0,559 | 0,559 | 0,345 | 0,496 | 0,496 |

**Lecture :**
- Une fois la fuite retirée, le débruitage n'apporte presque rien en valence (+0,007 de corrélation) et dégrade l'arousal. Le contexte de séance prédit mal la tonalité d'un discours.
- Le gain robuste vient de la **recalibration de l'échelle** : les moyennes brutes sont trop dispersées, à cause du bruit des textes courts, et le CCC le pénalise.
- Candidat le plus simple et le plus sûr : **brut recalibré** (`outputs/gg_senat_raw_ccc.csv`).

**Limite :** « vrai » désigne ici le niveau lexical NRC latent, c'est-à-dire la moyenne qu'on obtiendrait sur un discours infiniment long. Si la cible officielle est la mesure bruitée elle-même, c'est le brut non recalibré qui gagne. Seul le leaderboard tranchera.

### 2e fuite (contexte hebdomadaire) et correction
Le split était groupé **par jour**, mais l'a priori utilisait la moyenne leave-one-out de la **semaine**. Les features d'une ligne d'entraînement contenaient donc les `nrc_*_mean`, qui servent de cible proxy, des lignes de validation des autres jours de la même semaine. Correction : split et validation croisée groupés **par semaine** (`SPLIT_KEY = "week"`), avec une assertion qui vérifie qu'aucun jour ni aucune semaine n'est partagé.

| Validation groupée par semaine (41 350 discours) | brut | brut recalibré | a priori seul | Bayes empirique | Bayes empirique recalibré |
|---|---|---|---|---|---|
| CCC valence | 0,360 | **0,468** | 0,224 | 0,354 | 0,462 |
| CCC arousal | 0,432 | **0,525** | 0,089 | 0,338 | 0,454 |

→ Le débruitage ne bat plus le brut recalibré, ni en valence ni en arousal.

**Limite de fond :** sans label, la « vérité » de toutes ces validations est construite à partir de la même colonne `nrc_*_mean` que les prédictions, via notre propre modèle de bruit. Ces CCC mesurent la cohérence interne de la méthode, **pas** la performance sur la cible officielle.

### Soumission n°1 proposée à l'équipe : brut, tout le test
`scripts/gg_submission_raw.py` produit `outputs/gg_raw_all.csv` en 6 s : 372 812 `id`, dans l'ordre et au format de `y_test_zero.csv`, avec `nrc_V_mean` et `nrc_A_mean` recopiés sans transformation (valeurs vérifiées identiques).
Hypothèse testée : la cible est (presque) `nrc_*_mean`. Une moyenne de segments pondérée par le nombre de mots reconnus égale en effet la moyenne globale des mots reconnus.
- CCC proche de 1 → hypothèse confirmée, ne rien recalibrer.
- CCC moyen → la cible vient d'un autre calcul ; tester alors `nrc_*_median`, des combinaisons de quantiles, puis la version recalibrée.

### Test local de scénarios (sans label)
`scripts/gg_ccc_scenarios.py` : pour chaque définition plausible de la cible construite à partir des colonnes fournies, on calcule le CCC qu'on obtiendrait en soumettant chaque candidat (Sénat, train, 217 474 lignes, moyenne V/A).

| soumis \ cible | mean | median | midq | balance | mean_cal | shrunk |
|---|---|---|---|---|---|---|
| **mean** (fichier soumis) | **1,000** | 0,877 | 0,944 | 0,656 | 0,588 | 0,295 |
| median | 0,877 | 1,000 | 0,736 | 0,559 | 0,494 | 0,205 |
| midq | 0,944 | 0,736 | 1,000 | 0,694 | 0,510 | 0,293 |
| balance | 0,656 | 0,559 | 0,694 | 1,000 | 0,259 | 0,137 |
| mean_cal | 0,588 | 0,494 | 0,510 | 0,259 | 1,000 | 0,630 |
| shrunk | 0,295 | 0,205 | 0,293 | 0,137 | 0,630 | 1,000 |

Lecture : `mean` reste au-dessus de 0,87 pour toutes les définitions qui sont des statistiques directes des mots (moyenne, médiane, milieu des quantiles). Le score chute si la cible est remise à l'échelle ou débruitée, car le CCC pénalise la différence de dispersion. Limite : tous ces scénarios dérivent du même lexique NRC. Si la cible vient d'un autre calcul (par exemple un modèle appliqué segment par segment), ce tableau ne dit rien.

## Labels créés + modèle texte sans fuite (`scripts/gg_senat_pseudolabel.py`)

Il n'existe pas de `y_train` : on fabrique les labels, puis on entraîne un modèle qui doit les retrouver **sans accès aux colonnes qui ont servi à les construire**.

- **Labels :** `y_V = nrc_V_mean`, `y_A = nrc_A_mean`, uniquement si le discours a au moins 10 mots du lexique. Poids n/(n+k), avec k = s²/τ² estimé sur l'entraînement seulement (92 en valence, 55 en arousal).
- **Entrées :** notre propre TF-IDF de mots (1-2 grammes, 200k termes, appris sur l'entraînement seulement), plus 161 features fournies (GloVe, style, `native_*`, `en_*`, année). **Aucune colonne `nrc_*` ni `ctx_*`** : le script le vérifie.
- **Contrôles :**
  - doublons et textes de remplissage retirés avant le split ;
  - split groupé par semaine, sans semaine partagée (vérifié par assertion) ;
  - TF-IDF, standardisation et modèles ajustés sur l'entraînement seulement ;
  - hyperparamètres fixés à l'avance ;
  - modèle final réentraîné sur tout le train pour prédire le test.

| Validation (28 440 discours labellisés, semaines jamais vues) | CCC valence | CCC arousal | Pearson valence | Pearson arousal |
|---|---|---|---|---|
| Ridge (TF-IDF + dense) | **0,788** | **0,816** | 0,821 | 0,841 |
| HistGBR (dense) | 0,711 | 0,736 | 0,746 | 0,766 |
| Moyenne des deux (choix fixé avant de voir la validation, soumis) | 0,761 | 0,788 | 0,801 | 0,820 |

Durée : 8 min 25. Prédictions Sénat : `outputs/gg_senat_textmodel.csv`.

**Limites :**
- Les CCC mesurent la capacité à retrouver **nos** labels, pas la cible officielle.
- La validation ne porte que sur les discours d'au moins 10 mots du lexique. Pour les plus courts, le label est trop bruité pour évaluer.
- Prédictions sous-dispersées : σ 0,022 contre 0,031 en valence. Le CCC le pénalise, et une recalibration ajustée sur l'entraînement est à tester.
- Choisir la ridge seule *après* avoir vu la validation serait une sélection sur la validation. Il faut la refaire par validation croisée interne.

### v2 : on garde les textes courts (2026-11-28)
v1 excluait les discours de moins de 10 mots du lexique, soit **51 % du test du Sénat**, alors que ce sont les plus émotionnels (« Chiche ! », « Bien dit ! »). La cible étant l'émotion du texte lui-même, le label d'un texte court est exact, pas bruité. Seulement 0,1 % des textes du test existent dans le train : la validation doit donc porter sur des textes jamais vus, ce que garantit le dédoublonnage avant le split.

Changements :
- labels pour tous les discours avec n ≥ 1 ;
- poids d'importance par tranche de longueur (1-3 / 4-9 / ≥ 10), calculés à partir des seuls `n` du test, pour reproduire sa répartition (26 % / 25 % / 50 %) ;
- CCC rapporté avec cette pondération, et par tranche.

| Validation v2 (41 350 discours) | CCC valence pondéré | 1-3 | 4-9 | ≥ 10 | CCC arousal pondéré | 1-3 | 4-9 | ≥ 10 |
|---|---|---|---|---|---|---|---|---|
| Ridge | **0,753** | 0,728 | 0,809 | 0,791 | 0,713 | 0,697 | 0,720 | 0,797 |
| HistGBR | 0,699 | 0,696 | 0,710 | 0,667 | 0,702 | 0,712 | 0,656 | 0,697 |
| Moyenne (soumise) | 0,749 | 0,729 | 0,789 | **0,800** | **0,732** | 0,722 | 0,726 | **0,813** |

Durée : 13 min 50. Les prédictions remplacent `outputs/gg_senat_textmodel.csv`. Les deux modèles sont complémentaires en arousal, d'où l'intérêt de la moyenne. Les prédictions restent sous-dispersées (σ 0,042 contre 0,058 en valence) : prochaine étape, une recalibration ajustée sur l'entraînement.

### Recalibration CCC (2026-11-28)
Pour une corrélation donnée, le CCC est maximal quand la moyenne et l'écart-type des prédictions égalent ceux des labels. Ces paramètres sont estimés sur des **prédictions hors pli** de la part entraînement (3 plis groupés par semaine), jamais sur la validation ni sur des prédictions faites sur les données d'entraînement elles-mêmes. Recalibration globale ou par tranche de longueur : la variante par tranche est choisie sur le CCC hors pli (V 0,7789 contre 0,7779 ; A 0,7627 contre 0,7623).

| Validation Sénat (pondérée comme le test) | sans recalibration | globale | **par tranche (retenue)** |
|---|---|---|---|
| CCC valence | 0,749 | 0,798 | **0,799** |
| CCC arousal | 0,732 | 0,785 | **0,786** |

Par tranche (retenue) : V 1-3 : 0,791 · 4-9 : 0,817 · ≥ 10 : 0,821 ; A 0,783 · 0,773 · 0,831. Durée : 28 min. Fichiers : `outputs/gg_senat_textmodel.csv` (recalibré) et `outputs/gg_senat_textmodel_uncal.csv`.

### Modèle tout parlement (2026-11-28)
Voir `docs/gg_pipeline.md`, section 5.2, pour le protocole complet et le tableau. En résumé : sur l'Italie (jamais vue), CCC valence 0,651 (0,641 recalibré) et arousal 0,517 (recalibré). Le jeu de features `en` est choisi en mettant de côté une langue entière. Mettre de côté un seul parlement aurait choisi `en_src`, moins bon sur l'Italie.

## Conclusion
À compléter après les premières soumissions : `s1_raw` comme référence, puis `s3_context`.

Limites :
- L'auto-vérification suppose que la cible est proche d'une moyenne lexicale pondérée. Si la cible officielle vient d'un autre modèle, le gain ne se transfère pas forcément.
- Le rétrécissement vers l'a priori contracte la dispersion des prédictions. Avec une métrique de type corrélation, c'est sans effet. Avec une MSE, c'est voulu.
