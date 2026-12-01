---
# En-tête lu par tools/update_knowledge.py -> docs/KNOWLEDGE.md. Obligatoire.
auteur: gg
date: 2026-11-28
branche: claude/project-thread-anetbk
statut: en-cours
runs: [local_gg_20261128_comparaison-parlements]
enseignements:
  - axe: donnees
    verdict: marche
    texte: "Tâche 2 : le Sénat est moins activé que l'Assemblée. L'arousal ajusté (longueur, année) est inférieur de 0,12 SD (NRC sur traduction), 0,15 SD (modèle gg) et 0,19 SD (lexique tg en français). Le signe est le même les 18 années de 2007 à 2024, pour les 3 instruments et les 6 tranches de longueur. L'écart passe d'environ −0,05 SD en 2007 à −0,15/−0,35 SD en 2024."
  - axe: donnees
    verdict: marche
    texte: "Tâche 2 : l'arousal des Communes augmente de 1988 à 2019 pour les 3 instruments, de +0,05 à +0,10 SD par décennie (IC95 ±0,004), soit environ +0,2 à +0,3 SD en 31 ans. La hausse est graduelle et ne se concentre pas sur la période du Brexit. Pas de tendance commune au Congrès (arousal −0,02 à +0,04 SD/décennie, signes divergents)."
  - axe: approche
    verdict: echec
    texte: "Tâche 2 : les instruments d'émotion s'accordent peu entre eux. Spearman NRC/tg en valence : 0,07 au Sénat, 0,24 à l'Assemblée, 0,44 aux Communes, 0,56 au Congrès. L'écart de valence Sénat − Assemblée change de signe selon l'instrument (−0,08 SD avec NRC, +0,12 SD avec tg). Aucun constat en valence ni en niveau France/monde anglophone n'est défendable."
  - axe: donnees
    verdict: mitige
    texte: "Tâche 2 : l'écart House/Senate (chambres repérées par les formules d'adresse) est gonflé par un artefact. Masquer ces mots dans le lexique tg fait passer la valence du Senate de −0,83 à −0,47 SD (« president » vaut −0,23). Hors procédure, la valence reste plus basse pour les 3 instruments (−0,24 / −0,07 / −0,32 SD). L'arousal reste discordant (−0,42 / +0,28 / −0,15 SD)."
  - axe: approche
    verdict: marche
    texte: "Tâche 2 : l'écart d'arousal Sénat < AN est surtout compositionnel. Il se concentre dans les discours de procédure (amendements, présidence) : −0,19 à −0,41 SD. Hors procédure, il tombe à −0,00 / −0,08 SD selon 4 définitions. Le Sénat a 1,7 à 3,7 fois plus de discours de procédure. Les IC groupés par journée de séance sont à peine plus larges (±0,01 SD)."
  - axe: donnees
    verdict: marche
    texte: "Tâche 2 : les marqueurs de ponctuation et de réaction dépendent des conventions de transcription. « ! » figure dans 23 à 27 % des discours français contre 0,2 à 0,3 % en anglais. Des réactions de la salle sont notées dans 2,1 % des discours de l'Assemblée contre ≤ 0,07 % ailleurs. Ils ne sont pas comparables d'un parlement à l'autre."
  - axe: approche
    verdict: marche
    texte: "Tâche 2 : le vérificateur d'affirmations (`emotion_audit/`) audite n'importe quel modèle donné comme table de scores, avec en option une fonction texte → V/A pour le placebo et le bruit. Sur 11 affirmations, l'instrument provisoire (tg V4, mode complet) et le modèle gg (table seule) rendent le même verdict 8 fois sur 11. Le substitut lexical reproduit 84 à 104 % des écarts (R² hors échantillon 0,72 à 0,96). Un audit complet de 49 affirmations prend environ 25 min sur 4 cœurs, ou 4 min en table seule."
  - axe: donnees
    verdict: mitige
    texte: "Tâche 2, avec tg V4 : la hausse d'arousal des Communes (+0,086 SD par décennie) tombe à +0,042 quand on efface les formules d'adresse (« hon », « gentleman », « friend »). La moitié de la tendance vient donc du recul de ces formules, notées comme calmes. Verdict : fragile."
---

# Comparer l'émotionalité entre parlements (Tâche 2)

**Agent(s) utilisé(s) :** Claude Code (Claude Opus 5.5, `claude-opus-5-5`), pour Guillaume (gg).
**Diffère de** [`2026-11-27_gg_score-non-supervise.md`](2026-11-27_gg_score-non-supervise.md) : on ne prédit rien pour le leaderboard. On réutilise les instruments de mesure de l'équipe pour décrire et comparer les parlements.

## Question et hypothèse

Peut-on dégager 2 ou 3 constats sur l'émotion parlementaire (France, Royaume-Uni, États-Unis) qui ne dépendent pas de l'instrument de mesure ? Il n'existe pas de `y_train`. Toute mesure de l'émotion est donc un instrument imparfait. Un constat n'est retenu que s'il a **le même signe avec trois instruments indépendants dans leur construction** :

| Instrument | Construction | Langue du texte mesuré | Force | Faiblesse |
|---|---|---|---|---|
| **NRC brut** (`nrc_*_mean`) | moyenne du lexique NRC VAD v2.1, fourni par les organisateurs | **traduction anglaise** pour le FR | référence commune aux 4 parlements | traduction automatique ; bruit élevé pour les textes courts |
| **Modèle gg** (`gg_universal.py`, ridge + HistGBR, features `en`, recalibration CCC) | appris sur NRC, sans `source` ni année | features de la traduction anglaise | lisse le bruit | même dépendance à la traduction ; recopie NRC en partie |
| **Lexique tg V4** (`tg/affective-intelligence`) | lexiques appris sur le corpus (PPMI + SVD), ridge sur ~220 ancres manuelles par langue | **langue source** (FR natif) | aucune traduction, aucun modèle pré-entraîné | lexiques FR et EN distincts : **niveaux non comparables entre langues** |

Mesures retenues : valence `ridge0.1_V_mean` et arousal `direct_A_mean` (les meilleurs estimateurs de V4 sur les ancres, d'après le rapport de Thomas).

## Changement / reproduction

- **Modèle gg :** `scripts/gg_parl_score.py`. Chaque parlement (lignes train et test) est noté par un modèle entraîné sur les **3 autres** (LOPO). Un écart entre parlements ne peut donc pas venir de ce que le modèle aurait mémorisé un parlement. L'Italie est notée par le modèle entraîné sur les 4. CCC modèle/NRC : 0,64 à 0,71 en valence ; 0,39 à 0,67 en arousal (le plus faible au Congrès).
- **tg V4 :** code de `origin/tg/affective-intelligence` (commit `107dc48`) **réexécuté tel quel** : V3 `prep` et `fit` en mode CPU, puis V4 `fit` et `score`. Les embeddings viennent d'une SVD CPU, pas GPU. La reproduction est proche sans être identique :
  - V3, CCC des ancres directes : FR 0,607 (Thomas 0,597), EN 0,768 (0,774) ;
  - V4 ridge0.1 V : FR 0,681 (0,702), EN 0,780 (0,804).
- **Chambres US :** `scripts/gg_parl_us_chamber.py` (formules d'adresse ; voir le constat ✗ 2).
- **Analyse :** `scripts/gg_parl_build.py`, `gg_parl_analyse.py`, `gg_parl_figs.py`.
- **Données :** doublons exacts et textes de remplissage retirés (filtres de `gg_clean_text.py`), puis discours avec n ≥ 1 mot NRC. Il reste 983 973 discours train + test : Assemblée 235 k, Sénat 204 k, Communes 297 k, Congrès 248 k.
- **Contrôles :**
  - **longueur** : 6 tranches de nombre de mots en langue source, effets fixes ou repondération ;
  - **année** : effets fixes ;
  - **fenêtre commune 2007-2019** pour les tendances.
- Les écarts sont exprimés en **écarts-types (SD) de la mesure**, pour comparer des instruments d'échelles différentes.

## Résultats

### Constat 1 : le Sénat est moins activé que l'Assemblée nationale, et l'écart se creuse

| Instrument | Écart d'arousal Sénat − AN, ajusté longueur + année (SD) | Années où le Sénat est sous l'AN (2007-2024) |
|---|---|---|
| NRC (traduction) | **−0,12** [−0,13 ; −0,11] | 18 / 18 |
| Modèle gg | **−0,15** [−0,16 ; −0,14] | 18 / 18 |
| Lexique tg (français natif) | **−0,19** [−0,20 ; −0,19] | 18 / 18 |

- Le signe est négatif dans les 6 tranches de longueur, pour les 3 instruments (de −0,01 à −0,26 SD).
- L'écart passe d'environ −0,05 SD en 2007-2011 à −0,15 / −0,35 SD en 2022-2024 (figure 2).
- **La valence n'est pas robuste.** L'écart vaut −0,08 SD avec NRC et −0,08 SD avec gg, mais **+0,12 SD avec tg**. Aucune conclusion en valence.

![Écart Sénat − Assemblée](fig_comparaison/f2_ecart_senat_an.png)

### Constat 2 : l'arousal augmente aux Communes depuis 1988, pas au Congrès

| Pente d'arousal (SD par décennie, ajustée longueur) | NRC | gg | tg |
|---|---|---|---|
| Communes 1988-2019 | +0,10 | +0,05 | +0,09 |
| Congrès 1994-2024 | +0,04 | +0,01 | −0,02 |

- Aux Communes, la hausse est **graduelle**, d'environ 0,2 à 0,3 SD en 31 ans. Elle n'est pas concentrée sur 2016-2019 (figure 1).
- Au Congrès, les trois instruments ne s'accordent pas.
- Côté français, les tendances 2007-2019 changent de signe selon l'instrument (AN : −0,11 à +0,05 SD/décennie). **Pas de tendance défendable en France.**

![Arousal annuel](fig_comparaison/f1_arousal_annuel.png)

### Constat 3 (méthodologique) : comparer des parlements de langues différentes n'est pas identifié avec ces données

1. **Les instruments s'accordent peu** (figure 3). Spearman NRC/tg :
   - en valence : 0,07 (Sénat), 0,24 (AN), 0,44 (Communes), 0,56 (Congrès) ;
   - en arousal : 0,15 à 0,26.

   **L'accord est le plus faible en français, justement là où NRC passe par une traduction.**
2. **Le niveau France vs monde anglophone n'est pas identifiable :**
   - NRC place les parlements anglophones plus haut en valence (0,568-0,574 contre 0,552-0,556, environ +0,3 SD) ;
   - mais l'Italie, elle aussi traduite, est au niveau anglophone (0,569). On ne peut donc pas attribuer l'écart à « la France » plutôt qu'à la traduction ;
   - les lexiques tg FR et EN ne sont pas sur la même échelle.
3. **La dispersion supérieure des discours français est un effet de longueur.** L'écart-type NRC brut vaut 0,062 / 0,058 en FR contre 0,039 / 0,041 en EN, mais il est presque identique à longueur égale : 0,034 contre 0,033-0,036 pour 31-60 mots. Les discours français sont plus courts : médiane de 32 mots à l'AN et 47 au Sénat, contre 72 aux Communes et 68 au Congrès.
4. **Les marqueurs rhétoriques reflètent les conventions de transcription,** pas seulement le style :
   - « ! » : 23 % (AN) et 27 % (Sénat) des discours, contre 0,3 % (Communes) et 0,2 % (Congrès) ;
   - réactions de la salle : 2,1 % à l'AN, contre ≤ 0,07 % ailleurs ;
   - questions : 38 % aux Communes (questions au gouvernement).

   Ils ne permettent que des comparaisons **intra-parlement**.

![Accord entre instruments](fig_comparaison/f3_accord_instruments.png)

### Ce qui est écarté (✗)

- ✗ 1. **Valence, quel que soit l'axe :** le signe dépend de l'instrument.
- ✗ 2. **House vs Senate au Congrès** *(corrigé ensuite : voir « Mise à jour » ci-dessous)* **: artefact de mesure.** Les chambres sont repérées par les formules d'adresse (« Mr. Speaker », « gentleman from » contre « Mr. President », « Senator from »). Ces mots sont eux-mêmes notés : dans le lexique tg, « president » vaut V −0,23 (confiance 0,93) et « gentleman » +0,27. On obtient ainsi un Senate à −0,83 SD en valence avec tg, et un arousal qui vaut −0,42 SD (NRC), +0,28 SD (gg) ou −0,21 SD (tg). La comparaison haute/basse ne se réplique donc **pas** proprement aux États-Unis tant que ces mots ne sont pas masqués.

## Biais et limites (à reprendre dans le dossier de méthode)

- **Langue et traduction :** NRC et les features `en_*` des discours français et italiens sont calculées sur une traduction automatique. tg évite la traduction, mais ses deux lexiques ne partagent pas d'échelle.
- **Circularité :** le modèle gg est appris sur NRC, donc NRC et gg ne sont pas indépendants. Seul tg est construit sans NRC. C'est pourquoi le constat 1 repose sur l'accord avec tg.
- **Longueur :** les textes sont plafonnés à environ 440 mots, et un discours plus court donne une moyenne plus bruitée. Tous les écarts sont ajustés par tranche de longueur.
- **Échantillonnage :** les 4 sources sont équilibrées par construction (217 474 discours de train chacune). Les effectifs annuels ne mesurent donc pas l'activité parlementaire. Les périodes diffèrent : Communes 1988-2019, Sénat 1996-2026, Congrès 1994-2024, AN 2007-2024. La fenêtre commune est 2007-2019.
- **Composition :** on n'a ni l'orateur, ni le parti, ni le sujet, ni le type de séance. L'écart Sénat/AN peut refléter les sujets (collectivités, textes techniques), la présidence de séance ou le rôle de l'opposition, et non un « tempérament » de chambre.
- **Inférence :** les IC95 (HC1) traitent chaque discours comme indépendant. Ils sont donc **trop étroits**, car les discours d'une même séance sont corrélés. La réplication année par année (18/18) est un meilleur indicateur de robustesse.
- **Validité :** aucun instrument n'est validé contre des annotations humaines (cf. priorité V5 de Thomas). On mesure un registre lexical, pas une émotion ressentie.

## Question de recherche proposée (White Book, article de 2 pages)

> **La chambre haute française parle-t-elle un registre émotionnel plus contenu que la chambre basse, et cet écart s'est-il creusé entre 2007 et 2024 ? Résiste-t-il au choix de l'instrument de mesure (lexique traduit, modèle appris, lexique natif) ?**

Le volet méthodologique (constat 3) en est la contribution « IA & démocratie » : une mesure d'émotion par IA peut produire des différences entre pays qui viennent de l'instrument, par la traduction, le lexique ou la transcription. On propose donc la triangulation d'instruments comme condition minimale avant toute comparaison internationale.

## Conclusion

- **Garder :** les constats 1 et 2, uniquement en arousal et dans les fenêtres indiquées.
- **Ne pas affirmer :** une France « plus » ou « moins » émotionnelle que le monde anglophone ; un écart House/Senate ; des tendances françaises.
- **Suite :**
  1. masquer les formules d'adresse et les mots de procédure, puis refaire House/Senate et Sénat/AN ;
  2. décomposer l'écart Sénat/AN par type de séance (questions au gouvernement contre examen des textes), à partir d'indices dans le texte ;
  3. annoter à l'aveugle 200 discours FR (Sénat et AN mélangés) pour valider le sens de l'écart.

## Mise à jour du 2026-11-28 (après-midi) : épreuves de composition et placebo

- **Sénat/AN (A2) :** voir `a2_procedure_sensibilite.csv`. 4 définitions des discours de procédure ont été testées : expression régulière large, stricte ≥ 1, stricte ≥ 1 ou présidence de séance, stricte ≥ 2 ou présidence. Hors procédure, l'écart d'arousal tombe à :
  - NRC : de −0,043 à −0,046 SD ;
  - gg : de −0,016 à −0,083 SD ;
  - tg : de +0,026 à −0,059 SD.

  À l'intérieur des discours de procédure, il atteint −0,15 à −0,41 SD. **Le constat 1 doit donc se lire ainsi : « le Sénat amende plus, et plus calmement ».** Il ne signifie pas « le Sénat parle plus calmement ».
- **Décomposition par mot (tg, arousal) :** les mots de procédure (« rectifié », « libellé », « insérer », « alinéa »…) expliquent environ 50 % de l'écart au niveau du corpus. Les élisions (« l' », « m' », « c' »), notées par erreur dans le lexique tg, en compensent environ 23 %. Ce défaut est à signaler à Thomas.
- **House/Senate (A3, placebo) :** masquer les formules d'adresse dans le lexique tg ramène la valence de −0,83 à −0,47 SD, et l'arousal de −0,21 à −0,15 SD. Hors procédure (unanimous consent, cloture, quorum, yield…), la valence reste négative pour les 3 instruments ; l'arousal reste discordant. Le ✗ 2 est donc **corrigé** : la valence plus basse du Senate est gonflée par l'artefact mais lui survit, sous deux réserves. Le placebo est partiel, car NRC et gg ne peuvent pas être recalculés sans les mots masqués. Et seuls les discours qui contiennent une formule d'adresse sont classés (80 % des discours US).
- Scripts : `scripts/gg_parl_procedure.py` (A1, A2), `scripts/gg_parl_placebo_us.py` (A3), `scripts/gg_parl_wordshift.py` (décomposition exacte).

## Mise à jour du 2026-11-28 (soir) : vérificateur indépendant du modèle

L'équipe ne gardera qu'un modèle. Le certificat ne peut donc pas reposer sur la concordance de plusieurs instruments. Il est recalculé avec le modèle audité seul, quel qu'il soit. Le code est dans `emotion_audit/` (voir son `README.md`) et se relance en une commande quand le modèle final sera choisi.

- **Entrées.**
  - Une table `split, id, valence, arousal`.
  - Facultatif : une fonction `textes, langue -> (n, 2)`, qui permet de renoter des textes modifiés.
  - Les métadonnées viennent des CSV fournis : 1 204 324 discours après retrait des doublons exacts et des « vidéo seulement ».
- **Épreuves.**
  0. Comparabilité : même langue, ou modèle déclaré calibré entre les langues.
  1. Contrôles : longueur et année ; IC 95 % groupé par journée de séance ; |effet| ≥ 0,05 SD.
  2. Stabilité : ≥ 80 % des années, ou des fenêtres de 10 ans pour une tendance.
  3. Placebo : effacement des formules d'adresse, des noms d'institution et des élisions, puis renotation.
  4. Composition : effet hors discours de procédure.
  5. Bruit : 20 % des mots effacés, puis renotation.
  - Référence NRC : signalée, mais hors verdict.
- **Explication.**
  - Substitut ridge sur les fréquences relatives de mots ; pénalité choisie sur 20 % des données tenues à part.
  - Décomposition mot par mot, avec quatre familles : procédure, adresse, élisions, fond.
  - Oaxaca-Blinder sur la longueur, la procédure, la ponctuation, les pronoms, la négation et les nombres.
  - Le substitut est **associatif** : un mot peut porter un écart parce qu'il signale un type de discours (« mr » au Congrès), sans que le modèle le note. C'est le placebo qui teste ce que le modèle lit vraiment.

Résultats sur les 11 affirmations. Effets en SD (ou en SD par décennie), ajustés.

| Affirmation | tg V4 (provisoire, complet) | gg (table seule) | Lecture |
|---|---|---|---|
| Sénat plus calme que l'AN | fragile, −0,19 ; hors procédure −0,00 | fragile, −0,15 | l'écart vient tout entier des discours de procédure (−0,41 dans la procédure) |
| Sénat plus négatif que l'AN | réfutée, +0,13 (NRC : −0,08) | non établie, −0,07 | dépend de l'instrument |
| L'AN s'échauffe depuis 2007 | non établie, −0,00 | certifiée*, +0,085 | dépend de l'instrument |
| Les Communes s'échauffent depuis 1988 | fragile, +0,086 ; adresse effacée +0,042 | fragile, +0,055 | moitié convention d'adresse, moitié fond |
| Les Communes deviennent plus négatives | non établie, +0,03 | non établie | — |
| Le Senate US plus négatif que la House | certifiée, −0,83 ; adresse effacée −0,52 | certifiée*, −0,16 | robuste mais gonflé par « president » |
| Le Senate US plus calme que la House | certifiée, −0,21 | réfutée*, +0,28 | dépend de l'instrument |
| Le Congrès s'échauffe depuis 1994 | non établie, −0,02 | non établie | — |
| Communes plus agitées que le Congrès | certifiée, +0,55 (NRC : −0,09) | certifiée*, +0,45 | NRC en désaccord |
| Communes plus négatives que le Congrès | certifiée, −0,51 | certifiée*, −0,21 | — |
| Parlements FR plus émotionnels que EN | non identifiable | non identifiable | échelles non comparables |

\* Mode table seule : le placebo et le bruit ne sont pas évalués.

La page web (`site/`, régénérée par `python -m emotion_audit.site`) sert aussi de maquette cliquable. Un composeur interroge un atlas de 38 comparaisons supplémentaires : toutes les paires de parlements et de chambres, et toutes les tendances, sur les deux axes.

**Limites propres au vérificateur.**
- Les seuils (0,05 SD, 80 %, 20 %) sont des conventions, fixées avant de voir les résultats. Ils sont exposés dans `run.py:CFG`.
- La définition de la procédure est une expression régulière (`data.py`). Sa sensibilité a été testée plus haut (4 définitions).
- La chambre des discours US est déduite des formules d'adresse ; environ 80 % des discours sont classés.
- Les placebos et le bruit portent sur un sous-échantillon de 8 000 discours par groupe.
