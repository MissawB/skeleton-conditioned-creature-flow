# Générateur de codes d'os : premier test

*4 novembre 2026. Fait suite à `2026-10-30-champs-par-os-design.md`, dont le §5 annonçait ce document, et à `reports/Bilan auto-encodeur champs par os.md`. Branche `feat/bone-fields`.*

## 1. Intention

Le but du projet reste une machine à créatures : n'importe quelle espèce, et des chimères pondérées dont les traits fusionnent. L'auto-encodeur de champs par os donne maintenant des surfaces bien plus propres que le modèle de points `appendage_v1`, mais il ne sait que recopier une créature existante. Ce test dit si un modèle génératif peut produire ces champs.

**Le critère de l'utilisateur : sur une planche, on devine d'où vient chaque créature.** Cela vaut pour une créature reconstruite (quelle créature réelle ?) et pour une chimère (quels parents ?). L'utilisateur juge à l'œil ; ce jugement prime sur les chiffres.

**Il veut les deux modes de tirage :** un tirage fixe redonne exactement la même créature, et un nouveau tirage donne une variante.

## 2. Buts, hors-buts, anti-buts

**Buts**
- Générer, à partir d'un squelette étendu et d'un résumé de forme, les codes de l'auto-encodeur de l'essai 13.
- Mesurer si les créatures et les parents restent reconnaissables.
- Dire, pour les chimères, si le générateur apporte quelque chose par rapport à un mélange direct des champs des parents.

**Hors-buts**
- **La vitesse et le navigateur.** Décidé par l'utilisateur pour ce test : on ne juge que la reconnaissance. L'évaluation actuelle prend de l'ordre de 25 s par créature, très loin de l'objectif final de 1 à 2 s.
- Les 40 218 créatures du jeu complet. Le test porte sur les 3 682 du cache de champs rééquilibré. Le passage à l'échelle est une décision ultérieure, à prendre seulement si ce test est concluant.
- Prédire le squelette, ou modifier la fusion de squelettes.
- Améliorer encore l'auto-encodeur, sauf si le préalable du §3 échoue.

**Anti-but : des créatures propres mais toutes semblables.** Ce serait un échec, même avec de bons scores de surface.

## 3. Préalable : le test de l'auto-encodeur

Le §5 de `2026-10-30-champs-par-os-design.md` juge sur l'ensemble d'évaluation réservé, avec le contrôle des coins du robot et des contrôles visuels. Résultats du 4 novembre (essai 13, 60 créatures réservées) :

| | out>0.02 | out>0.05 | lost | lost_far | coins du robot |
|---|---|---|---|---|---|
| Encodeur seul | **0.316 (échec)** | 0.030 | 0.174 | 0.212 | 0.019–0.047, 2 sur 8 au-dessus de 0.04 |
| **Codes affinés** (50 pas, pénalité 1.0) | **0.159** | 0.0015 | **0.134** | **0.160** | 0.020–0.041, 1 sur 8 au-dessus de 0.04 |
| appendage_v1 | 0.653 | 0.223 | 0.290 | 0.261 | 0.025–0.101 |
| plafond | 0.108 | 0 | 0.084 | 0.096 | 0.016–0.034 |
| objectif | < 0.25 | | < 0.18 | ≤ 0.261 | < 0.04 |

**Lecture.**
- **L'encodeur seul échoue,** mais il n'a plus besoin de réussir : à l'inférence, le générateur ne s'en sert pas. Il sert seulement à initialiser les cibles.
- **Les codes affinés passent les trois objectifs chiffrés.** Sur les coins, le maillage rate le seuil d'un millième sur un coin (0.041), et le champ lui-même reste sous 0.04 partout (0.015–0.037). Le nuage réel lui-même a deux coins au-dessus.
- **Ce résultat mesure la représentation, pas un modèle qui généralise :** ces codes utilisent les étiquettes de la créature.
- **L'écart entre validation et évaluation** (out>0.02 0.176 contre 0.316 pour l'encodeur) n'est pas expliqué. Les réglages ont été faits sur la validation, et les critères du §7 seront donc aussi relevés sur l'évaluation.

**Contrôles visuels, à faire juger par l'utilisateur sur `trial13_eval_refine.png`** (journal `.superpowers/sdd/2026-10-30-champs-par-os/`) : deux antennes séparées pour l'insecte, jambes séparées et tête à coins vifs pour le robot, pas de couture aux jonctions.

**L'utilisateur a validé cette planche le 4 novembre,** en précisant que **le trou dans les ailes reste un problème.** C'est un défaut connu de la représentation : à surveiller sur les planches, et à reprendre si le test aboutit.

**Essai 14 : à refaire sur le cache rééquilibré.** Le cache de l'essai 13 ne comptait que 321 animaux sur 2 003, car il prenait les premières créatures du catalogue sans regarder l'espèce. À la demande de l'utilisateur, il compte maintenant 2 000 animaux et 1 682 humanoïdes (`build_fields --train-animals 2000`). L'auto-encodeur est réentraîné avec les réglages de l'essai 13, puis réévalué sur l'ensemble réservé, encodeur seul et codes affinés. **Il devient la référence s'il tient les objectifs chiffrés avec ses codes affinés et si la planche reste au niveau de celle validée. Sinon, on en reparle.**

## 4. Représentation (figée pour ce test)

Par os : un code de 128 dimensions, et 16 ancres portant chacune une position locale (3) et un latent (64).

**Mesuré sur les 3 682 créatures d'entraînement :**
- os par créature : médiane 54, p99 101, maximum 128, soit 202 331 os au total ;
- jetons (1 code + 16 ancres par os) : environ 900 par créature en médiane, jusqu'à 2 176 ;
- sur un échantillon de 12 créatures de l'ancien cache, 88 % des os ont 16 ancres remplies et 0,3 % n'en ont aucune ; les autres en ont moins, car les doublons de l'échantillonnage sont vidés ;
- les positions locales montent à ±10 environ, car elles sont divisées par la longueur de l'os : une normalisation est nécessaire ;
- le mélange : 2 000 animaux pour 1 682 humanoïdes, tirés à 70 % d'animaux, soit environ 1,3 passage par époque pour un animal.

**Cibles : les codes affinés de l'essai 14** (`refine_codes`, 50 pas, pénalité 1.0), fixés une fois pour toutes. Ce sont 0,48 Go à 16 bits, et environ 8 h de GPU en une passe, au rythme de 8,1 s par créature mesuré sur la carte locale (à remesurer sur Kaggle ; grouper les créatures peut l'accélérer).

Sur l'essai 13, ces cibles donnent 0.097 / 0.0007 / 0.106 / 0.214 en validation (out>0.02, out>0.05, lost, lost_far), contre 0.176 / 0.007 / 0.125 / 0.259 pour l'encodeur seul. Les scores de l'essai 14 fixeront le plafond de ce que le générateur peut atteindre.

## 5. Générateur (choix du concepteur)

Ces choix ne viennent pas de l'utilisateur, qui les a vus résumés sans les valider un par un.

- **Flow matching**, comme le reste du projet. Le bruit initial fait le tirage : même bruit, même créature.
- **Positions d'ancres générées,** pas données. Une chimère n'a pas de surface réelle où les prendre.
- **Identité : un code de forme global `z`,** déterministe, lu sur le nuage par le `ShapeEncoder` existant et entraîné avec le générateur. L'étape 2a a montré qu'un `z` stochastique s'effondre. Sans `z`, deux créatures au squelette proche se confondraient.
- **Conditionnement par os :** chaque jeton connaît son os (position, repère, place dans le squelette, via le `SkeletonGraphEncoder` existant) et le rang de son ancre.
- **Pas de transport optimal.** Le rang de chaque jeton est fixé (os, puis rang d'ancre dans l'échantillonnage), donc l'appariement bruit-cible est indépendant. Le rang d'une ancre suit l'échantillonnage du point le plus éloigné : la première est le point le plus loin de l'articulation.
- **Ancres vides :** remplies pour le générateur par répétition des ancres remplies du même os, de façon que le champ décodé ne change pas ou presque. À vérifier par un test.

**Chimères :** on réutilise `data/axl/chimera_n.py` (squelette commun, poids par partie). Le `z` de chaque parent est lu sur son nuage privé des parties qui s'effacent dans la fusion, comme l'a établi la mesure de présence du 2 novembre, puis les `z` sont mélangés.

## 6. Déroulé et règles de décision

| Étape | Quoi | Coût attendu | On continue si |
|---|---|---|---|
| 0 | **Mélange direct, sans générateur** : pour un os commun à plusieurs parents, champ = moyenne pondérée des logits de chaque parent dans le repère de l'os (comme CharacterMixer) ; un os propre à un parent garde son code. La fusion crée des articulations virtuelles (`Union.origin` = −1 pour ce parent) : on y lit le code de l'os du parent sur lequel elles tombent, retrouvé grâce à `Union.pos`. Prototype jetable, il sert de référence | 1 à 2 jours, pas d'entraînement | Toujours : c'est une référence. Si la planche est déjà convaincante, on en reparle avant d'entraîner |
| 1 | **Calcul des cibles**, puis **surapprentissage de 100 créatures** (dont des animaux) | Environ 8 h de GPU pour les cibles, quelques heures pour le surapprentissage | Échantillons décodés : lost à moins de 1,5 fois celui des cibles sur ces 100 créatures, reconnaissance à ≥ 95 %. **Sinon on s'arrête** et on revoit les cibles |
| 2 | **Entraînement sur les 2 003 créatures**, sur le T4 de Kaggle | Une session de 690 min au plus | Voir §7 |
| 3 | **Planche de chimères** et score de part perçue | Moins d'un jour | Voir §7 |

Les seuils chiffrés de ce tableau et du §7 sont des propositions du concepteur, à ajuster à la lecture de l'étape 1.

**Un échec à l'étape 1 ou 2 n'entraîne pas de nouvel essai automatique :** on rapporte et on en reparle. Si la reconnaissance seule échoue alors que la surface est bonne, la piste suivante à discuter est un code d'identité par os au lieu d'un `z` global.

## 7. Critères

Mesurés sur les 60 créatures de validation, puis, une fois les réglages arrêtés, sur les 60 d'évaluation.

**Reconnaissance (nouveau score).** Pour chaque créature générée à partir d'un squelette et d'un `z` réels, on cherche la plus proche des 60 créatures réelles par distance de Chamfer. On compte combien de fois c'est la bonne.
- **Une version difficile est obligatoire :** le même score limité aux créatures du même groupe (animal, humanoïde), car le squelette seul peut déjà suffire à distinguer un animal d'un humanoïde.
- **Trois références** calculées de la même façon : `appendage_v1`, l'auto-encodeur de l'essai 13, et le générateur **sans `z`** (contrôle : quelle part vient du squelette seul ?).
- **But :** au moins aussi bien qu'`appendage_v1`, et nettement mieux que le générateur sans `z`.

**Surface :** `out>0.02`, `out>0.05`, `lost`, `lost_far`, comparés à `appendage_v1` (0.595 / 0.157 / 0.246 / 0.289 en validation). **But :** faire mieux sur `out>0.05` et `lost` sans reculer sur `lost_far`.

**Variantes :** deux tirages du même squelette et du même `z` doivent différer visiblement, tout en restant reconnaissables comme la même créature. Le tirage fixe doit redonner exactement la même créature à bruit égal (test).

**Chimères :** corrélation entre poids et part perçue, avec la mesure existante de `scripts/chimera_n_plates.py`, à comparer aux 0.89 actuels. Comparaison à l'œil avec le mélange direct de l'étape 0.

**L'utilisateur tranche sur les planches :** réel, `appendage_v1`, auto-encodeur, généré, et pour les chimères les parents et l'enfant. **Si les chiffres passent mais que l'on ne devine pas d'où vient chaque créature, le test échoue.**

## 8. Contraintes

- Python du `.venv` uniquement.
- **Tout le travail GPU se fait sur Kaggle** (décision de l'utilisateur, 4 novembre) : entraînements, affinage, évaluations, planches, mesures de mémoire. La carte locale n'est plus utilisée. Les tests, les constructions de cache et le rescorage de nuages sauvegardés restent en local, sur CPU.
- Le T4 de Kaggle offre 15 Go, avec micro-batchs (`training.micro_batch`) si la mémoire l'exige, et 690 min au plus par session.
- **Quota de 30 h par semaine :** le déroulé doit être réparti sur plusieurs semaines si besoin.
- Tout nouvel envoi de données vers Kaggle (dont les cibles, 0,48 Go) est confirmé par l'utilisateur avant l'envoi, avec sa taille.
- Messages à l'utilisateur en français, code et commentaires en anglais, dans le style du dépôt.

## 9. Laissé au constructeur

- L'architecture exacte du réseau de débruitage. À 2 057 jetons, l'attention complète pèse lourd : une alternance entre attention dans l'os et attention entre os est une piste naturelle, pas une obligation.
- La normalisation des positions, des codes et des latents, et leurs poids relatifs dans la perte.
- Le nombre de pas d'intégration et le solveur, tant que le tirage reste déterministe à bruit égal.
- La composition exacte des 100 créatures de l'étape 1, à condition d'y inclure des animaux et des créatures à plus de 75 os.
- La façon de rejouer `FieldDataset` pour fabriquer les cibles (le tirage de l'encodeur doit être reproductible et sauvegardé avec elles).
