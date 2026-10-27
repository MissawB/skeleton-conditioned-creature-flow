# Conception : étape 2b, passe visage et microbenchmark navigateur

**Date** : 2026-10-27
**Auteur** : MissawB
**Suite de** : `docs/superpowers/specs/2026-10-25-creatures-toutes-especes-chimeres-design.md` (§5, étape 2). Ce document est retiré de l'arbre par bc0fe82 ; on le lit avec `git show bc0fe82^:docs/superpowers/specs/2026-10-25-creatures-toutes-especes-chimeres-design.md`. Ses contraintes (§3) restent valables ici.

---

## 1. Intention

Le modèle global `axl_v4` (étape 2a, `checkpoints/axl_v4/model_epoch_010.pt`) donne des silhouettes justes, mais ses têtes sont des boules de points sans structure. L'étape 2 n'est terminée que si l'utilisateur reconnaît la tête et le visage des créatures jamais vues. La passe visage doit corriger ce défaut.

**Critère de l'utilisateur** : il ne cherche pas de détail particulier. En zoomant sur la tête, il doit voir **une structure cohérente** (crâne, museau ou bec, cornes, oreilles qui ressortent), **pas des points au hasard**. Le corps flou est secondaire et ce plan n'y touche pas : la tête est la priorité de l'utilisateur.

## 2. Ce qu'on sait déjà (mesures du 2026-10-27, `axl_v4`)

- **Les vraies têtes sont lisibles à 8192 points** : sur une planche de 12 créatures de test, en vue de face et de profil, dans un rayon de 0.25 autour de l'articulation de la tête. À 2048 points, il ne reste qu'environ 300 points dans la tête, ce qui devient maigre. La part de points dans ce rayon a une médiane de 15 % (p10 6,5 %, p90 25 %), soit environ 1 200 points par tête dans le cache à 8192 points.
- **Densifier `axl_v4` ne sert à rien.** À 8192 et 16 384 points, sa tête reste une boule épaisse qui se remplit davantage. Passer de 10 à 50 pas d'Euler laisse l'écart médian généré → réel inchangé (0.0286 à 8192 points), pour un espacement naturel entre vrais points d'environ 0.011. Le flou vient donc du modèle, pas de la densité ni de l'intégration. Interroger le même modèle restreint à la tête (l'une des deux pistes du document de l'étape 2) est donc écarté.
- **Vitesse de `axl_v4` sur la RTX 4060** (Euler 10, bf16, une créature) : 0,5 s à 2048 et à 8192 points, 1,4 s à 16 384.
- **Repérage de la tête** : `pipeline.creature_eval.head_joint` prend l'articulation nommée comme une tête la moins profonde (`HEAD_WORDS` : head, skull, face, snout, beak, jaw ; « forehead » exclu), sinon la feuille la plus haute. 1 462 créatures de test sur 1 736 (84 %) ont une articulation nommée.

## 3. Objectifs, non-objectifs, anti-objectifs

**Objectifs**
- Un **modèle de tête** dédié, qui génère un nuage dense de la tête seule. Il est entraîné sur des têtes recadrées et ramenées à l'échelle unité, pour que la tête occupe toute la résolution du modèle.
- Une génération de la tête **raccordée** au nuage global : même position, même échelle, pas de couture visible au cou.
- Un **microbenchmark navigateur** (ONNX Runtime Web, WebGPU) qui dit combien de points la passe globale peut porter en 1 à 2 s.

**Non-objectifs**
- Améliorer le corps ou le modèle global.
- L'intégration dans la visionneuse (bouton « Détailler le visage ») : c'est l'étape 4. Ici, la passe visage est utilisable en Python et produit des planches.
- Le mélange des chimères : c'est l'étape 3. Ce plan doit seulement ne pas l'empêcher (voir §4, conditionnement).

**Anti-objectifs**
- Une tête nette mais qui ne correspond pas à la créature : le bec d'un oiseau sur un loup, ou une tête décalée par rapport au cou.
- Une couture visible : un anneau vide ou une surépaisseur au cou, un saut d'échelle.
- Une tête plus lisible pour les humanoïdes seulement, alors que les animaux restent des boules.
- Un entraînement de plusieurs jours.

## 4. Décisions

Ces choix ont été proposés par le concepteur et acceptés par l'utilisateur (« c'est bon »).

- **Modèle de tête séparé**, plus petit que le modèle global, sur la même base : flow matching, OT en ligne sur GPU, EMA, bf16, Euler 10, entraîneur et reprise sur checkpoint existants.
- **Données** : pour chaque créature du cache Articulation-XL (8192 points), les points dans un rayon autour de l'articulation de la tête, recentrés sur elle et divisés par ce rayon. Le modèle travaille donc dans un repère local d'échelle unité. Le recadrage subit la même augmentation par déformation du squelette que l'étape 2a, appliquée avant le recadrage.
- **Conditionnement** :
  - le **sous-arbre de la tête et son voisinage** (cou, tête, mâchoire, oreilles, cornes s'il y en a), exprimé dans le même repère local ;
  - le **code z de la créature entière**, produit par l'encodeur de forme du modèle global `axl_v4`. C'est ce qui permettra à l'étape 3 de mélanger aussi les visages, avec le même $z$ mélangé que pour le corps.
- **Assemblage à la génération** : le modèle global génère la créature, le modèle de tête génère la tête. On replace la tête à la position et à l'échelle de la tête globale, puis on remplace les points globaux de la région de la tête par ceux du modèle de tête. Le raccord se fait par un recouvrement large de la zone du cou, avec un fondu progressif entre les deux nuages.
- **Mesure de réussite** :
  - une **planche fixe** de têtes de créatures de test jamais vues, en vues de face et de profil, avec côte à côte réel / `axl_v4` / passe visage. C'est l'utilisateur qui juge à l'œil ;
  - **mode de jugement (choix du concepteur)** : la planche est jugée **avec $z$**, encodé depuis le vrai nuage de la créature. C'est le mode du produit : une créature du catalogue a toujours son code, et une chimère a un mélange de vrais codes. C'est donc proche d'une reconstruction, et la planche le dit. Une colonne « squelette seul » ($z$ nul) est affichée à titre d'information, sans être un critère. Pour vérifier que le modèle n'est pas un simple copieur du code, on mesure aussi la sensibilité au squelette local, $z$ fixé ;
  - en appoint, l'écart médian généré → réel dans la tête, à comparer aux 0.0286 de `axl_v4` et à l'espacement naturel d'environ 0.011 ;
  - le temps d'entraînement et le temps de génération sont rapportés.
- **Budget** : entraînement de quelques heures sur la RTX 4060 (Kaggle possible). Génération de la tête en moins d'une seconde **en PyTorch sur la RTX 4060**. Le navigateur n'est pas une contrainte de ce plan pour le modèle de tête ; on le mesure seulement à titre indicatif (§5).
- **Point de décision après l'essai court (choix du concepteur)** :
  - on lance le run complet si la planche de l'essai montre des têtes structurées **et** si l'écart médian généré → réel dans la tête, ramené à l'échelle de la créature, passe sous **0.018** (`axl_v4` : 0.0286 ; espacement naturel : environ 0.011) ;
  - sinon, une seule passe de réglage est autorisée : rayon, nombre de points, taille du modèle ;
  - si elle échoue aussi, on s'arrête et on rapporte à l'utilisateur avant d'aller plus loin.

## 5. Microbenchmark navigateur

- Exporter le réseau de vitesse **global** `axl_v4` en ONNX (`torch.onnx.export(dynamo=True)`), sans la boucle d'Euler, qui tourne en JS.
- Le faire tourner dans ONNX Runtime Web avec WebGPU, Euler 10, à plusieurs nombres de points : au moins 2048, 4096 et 8192.
- Mesurer le temps total par créature sur la machine de l'utilisateur : RTX 4060, et si possible le GPU intégré du même PC. Comparer le résultat au nuage PyTorch (écart numérique faible attendu).
- **Exécution (choix du concepteur)** : le constructeur pilote lui-même la page dans Chrome ou Edge sur la machine, via Playwright ou Chrome DevTools, et collecte les temps sans intervention de l'utilisateur. Le GPU intégré est visé avec `powerPreference: "low-power"`. S'il n'est pas sélectionnable, on le note et on se contente de la RTX 4060.
- **Contraintes connues** (document de l'étape 2, §4) :
  - l'attention masquée n'est pas fusionnée dans ONNX Runtime WebGPU, et TopK/kNN n'y est pas disponible ;
  - si un opérateur ne passe pas, le noter et le contourner hors du graphe ou par une réécriture équivalente.
- **Sortie** : un tableau « points → secondes par créature » et le nombre de points retenu pour la passe globale (budget de 1 à 2 s). Le modèle de tête est mesuré de la même façon s'il est prêt.
- La page de benchmark est un outil local, pas une publication.

## 6. Contraintes

Celles du document de l'étape 2 (§3) s'appliquent :
- aucun achat ;
- `.venv` uniquement ;
- pur PyTorch, sans extension compilée ;
- l'existant reste fonctionnel ;
- pas de suppression de checkpoints sans accord ;
- un seul job GPU à la fois ;
- reprise sur checkpoint ;
- environ 30 Go de disque libre.

À cela s'ajoute : **le modèle global `axl_v4` n'est pas réentraîné.** Son encodeur de forme est utilisé tel quel.

## 7. Laissé au constructeur

- **Rayon du recadrage.** 0.25 sert pour la planche de l'étape 2a. Le rayon peut être fixe, ou dépendre de la taille de la tête (longueur des os du sous-arbre de la tête).
- **Nombre de points de la tête**, à l'entraînement et à la génération, et le remplissage des têtes qui ont peu de points dans le cache (la p10 est d'environ 500 points).
- **Le voisinage du squelette à garder**, et la façon de traiter les articulations qui sortent du rayon.
- **Taille et architecture du modèle de tête.** Réutiliser `CreatureDiT` en plus petit est le choix par défaut.
- **Régime de $z$.** On peut figer l'encodeur de `axl_v4` ou l'affiner (si on l'affine, le code du corps et celui de la tête divergent ; à éviter sauf mesure à l'appui), et choisir un taux d'abandon de $z$.
- **La règle exacte du fondu au cou** : largeur, pondération, gestion de la densité dans la zone de recouvrement.
- **Créatures sans tête nette** (16 % sans articulation nommée : serpents, jouets, objets à peine animés). Le repli actuel prend la feuille la plus haute. Le constructeur décide s'il faut exclure de l'entraînement les têtes douteuses (trop peu de points, articulation de repli), et ce que fait la passe visage sur ces créatures à la génération : la sauter est acceptable.
- **Orientation du repère local** : celle de la créature (déjà canonique), ou une orientation propre à la tête.

Chaque choix est consigné, avec la mesure qui l'a justifié, dans le ledger d'exécution du plan (`.superpowers/sdd/<plan>/progress.md`), puis dans `docs/resultats.md`.

## 8. Risques

- **Le gain d'échelle peut ne pas suffire.** L'hypothèse est qu'en ramenant la tête à l'échelle unité, la même précision relative divise l'erreur réelle par environ 4. Ce n'est pas mesuré. Il faut un premier essai court (sous-ensemble, une à deux heures) avant le run complet.
- **z peut trop dominer.** En 2a, $z$ écrase déjà en partie le squelette (sensibilité 0.68 → 0.19). Sur la tête, le modèle peut ignorer le squelette local. Il faut mesurer la même sensibilité sur le modèle de tête.
- **Couture au cou.**
- **Données hétérogènes** : yeux et dents internes, cheveux, casques et chapeaux sur les humanoïdes. Ils seront présents dans les têtes ; il faut les surveiller sur la planche.
- **Orientation** : 6 % d'échecs nets dans le cache (étape 1), qui donneront des têtes mal orientées.

## Avenant du 2026-10-27 : code propre aux têtes (choix de l'utilisateur après le second essai)

**Constat.** Le second essai, mené sur les têtes denses, échoue : il donne 0.028, alors que le seuil est 0.018. Un diagnostic de surapprentissage sur 100 têtes d'entraînement le confirme : le modèle sait reproduire des têtes individuelles. Il obtient 0.012 sur sa propre tête, contre 0.028 avec la tête d'une autre créature.

L'échec vient donc du conditionnement. Pour une créature inconnue, ni le squelette local ni le $z$ du corps ne disent à quoi ressemble son visage.

**Décision.** Le modèle de tête apprend son propre code $z_{tête}$. C'est le même mécanisme que pour le corps :
- un encodeur de forme est entraîné avec le modèle sur les recadrages de tête ;
- il est déterministe ($z$ = mu) ;
- son abandon est fixé à 0.3.

Le code n'est plus celui du corps. Cela remplace « z de `axl_v4` figé » (§7, régime de $z$).

- **Créature du catalogue** : son $z_{tête}$ vient de sa vraie tête dense.
- **Chimère (étape 3)** : on mélange les $z_{tête}$ des parents avec les mêmes poids que les $z$ du corps.
- **Évaluation** : elle se fait sur le jeu de test, avec $z_{tête}$ encodé depuis la vraie tête. C'est le pendant du mode « squelette + z » d'`axl_v4`.
- **Critères inchangés** : le seuil de 0.018 **et** une planche structurée.

`axl_v4` n'est toujours pas réentraîné.
