# Des os pour les appendices : conception

Date : 2026-10-28. Ce document fait suite à l'essai court du modèle à jetons (`docs/resultats.md`) et à l'état de l'art `reports/État de l'art appendices externes.md`, et complète `2026-10-27-modele-corps-parties-design.md`, dont les buts, la règle des chimères et les contraintes restent valables.

## 1. Intention

**Le modèle sait habiller les os.**
- Il ne perd que 11 % des points réels à moins de 0.05 du squelette, et même les os de 1 à 20 points sont couverts à 100 % en médiane.
- Ce qu'il perd, ce sont les parties **sans os** : 52 % des points à plus de 0.25 du squelette. Ce sont les ailes, les antennes, les coins d'une tête cubique, les carapaces.
- Les 32 jetons de forme n'ont gagné que 10 points à budget égal, sans différence visible sur la planche, et le squelette a été délaissé (sensibilité 0.07).

**Idée** (choix de l'utilisateur après l'état de l'art) : donner des os à ces parties.
- On ajoute au rig de chaque créature des branches qui suivent l'axe de ses appendices.
- Le modèle les habille alors comme le reste.
- Le squelette porte plus d'information, donc le code de forme a moins à retenir.
- Pour les chimères, une antenne devient une branche du squelette, qu'on garde, raccourcit ou retire d'un bloc : c'est la règle « logique » de l'utilisateur.

On y ajoute un **échantillonnage renforcé des parties fines** pour que ces nouveaux os aient des points à habiller : à 2048 points tirés au prorata de la surface, une antenne n'en a qu'une poignée.

## 2. Ce qui a été décidé

- **Par l'utilisateur** :
  - la piste « os pour les appendices » combinée à l'échantillonnage renforcé ;
  - les jetons ancrés dans l'espace ne viennent que si cela ne suffit pas ;
  - les latents par parties sont pour l'étape des chimères.
- **Par le concepteur** (à vérifier) :
  - **Os géométriques d'abord**, sans apprentissage, sur le CPU. Ce sont des squelettes courbes extraits des points du cache, dans la famille du L1-medial ou des centroïdes de sections, restreints aux régions loin du rig existant. Un rigger appris (Puppeteer, UniRig) vient seulement si la géométrie échoue, après vérification de sa licence et de son coût.
  - **Un fichier annexe, pas un nouveau cache.** Le disque n'a plus que 22 Go libres. Les os ajoutés (positions, parents, noms) et la réaffectation de peau des points concernés sont stockés à côté du cache actuel, qui n'est pas modifié. `AXLDataset` les applique à la lecture, en option.
  - **Peau des nouveaux os** : chaque point de l'appendice suit rigidement son nouvel os le plus proche (poids 1). L'augmentation par le squelette le déplace donc avec sa branche.
  - **Le modèle de l'essai** : l'architecture de `axl_v4`, avec son code unique de 64 nombres et sans jetons, pour isoler l'effet des os. Les jetons pourront être recombinés ensuite.
  - **Même protocole, même budget** : essai de 2 h contre `base_2h`, qui existe déjà.
  - **Où s'applique le sur-tirage** :
    - dans les nuages cibles de l'entraînement (`resample`). La densité générée sera donc plus forte sur les appendices, ce qui est acceptable puisqu'elle aide à les lire ;
    - l'encodeur de forme lit le même nuage à l'entraînement. À l'évaluation, le code z est donc calculé sur un nuage réel tiré **avec le même sur-tirage** (fichier annexe des créatures de test), pour éviter un décalage ;
    - les mesures, elles, restent faites contre le nuage réel uniforme du protocole, sans changement.
  - **Contrôle des os avant l'entraînement** :
    - les anti-buts du §3 (pas d'os parasite, pas d'os à travers le vide) **l'emportent** sur la cible chiffrée ;
    - si, après ajout, plus de **10 %** des points restent à plus de 0.25 du squelette (on vise moins de 5 %), la géométrie a échoué : on s'arrête et on fait un rapport ;
    - le recours à un rigger appris demande l'accord de l'utilisateur (téléchargement de gros modèles, licence) ;
    - entre 5 et 10 %, l'essai court a lieu, et la planche des rigs est jointe au rapport.
  - **Calcul de la part de points loin du squelette** : sur tous les points mis ensemble, comme les autres buts, et sur les 60 + 60 créatures d'évaluation et de validation. Le chiffre de départ est remesuré par le même script : il est d'environ 23 % pour l'évaluation sur tous les points (16 % était la médiane par créature).
  - **Sensibilité au squelette** : mesurée **sur les rigs étendus**, qui sont ceux que le modèle connaît. Elle est consignée à côté des 0.21 de `base_2h`, sachant qu'elle n'est pas strictement comparable.

## 3. Buts, non-buts, anti-buts

**Buts de l'essai court**, sur les 60 créatures d'évaluation et les 60 de validation (`scripts/measure_haze.py`).
- **Mesure de référence** : « perdus loin » se calcule par rapport au **squelette d'origine**, pour comparer honnêtement à `axl_v4` et à `base_2h`. C'est le même nuage réel et la même définition.
- **Points perdus loin du squelette d'origine** : au moins **10 points de mieux que `base_2h`** (57.2 % éval, 51.8 % val), **sur l'évaluation et sur la validation**.
- **Sensibilité au squelette** : au moins **0.19**, et c'est une condition de passage cette fois.
- **Flou** : la part des points générés à plus de 0.05 ne dépasse pas celle de `base_2h` (40.8 %).
- **Planche des parents** : l'insecte a ses antennes, et la tête du robot est moins ronde. **Planche de mélange** : logique au sens de la spec précédente (pas de débris, de bouts flottants ou de superpositions). C'est l'utilisateur qui juge.
- **Qualité des os ajoutés**, mesurée avant tout entraînement :
  - part des points à plus de 0.25 du squelette **après ajout** (tous les points ensemble) : d'environ 23 % à moins de 5 % ;
  - nombre médian d'os ajoutés par créature, consigné ;
  - planche des rigs étendus sur 12 créatures fixes, dont l'insecte et le robot.

Les buts finaux de la spec du 2026-10-27 (moins de 30 % perdus loin, moins de 18 % au total) restent ceux du modèle livré, après l'entraînement long.

**Non-buts** :
- le rig n'a pas à être animable proprement (articulations anatomiques, noms) : il sert à conditionner la forme ;
- reconstruire le cache depuis les maillages ;
- le rigger appris, sauf échec de la géométrie.

**Anti-buts**, des échecs même si les chiffres s'améliorent :
- des os parasites dans les zones déjà couvertes, ou sur le corps lui-même (un « os » par bourrelet) : seules les régions loin du rig existant en reçoivent ;
- des os qui traversent le vide entre deux parties : une branche relie seulement des points connexes de la même région ;
- toucher au cache existant ou à `axl_v4`.

## 4. Contraintes

Celles de la spec du 2026-10-27, notamment :
- `.venv` uniquement ; pur PyTorch, NumPy et SciPy, sans extension compilée ;
- ressources gratuites ;
- un seul job GPU local ;
- accord avant Kaggle, merge ou suppression de checkpoint ;
- l'existant reste fonctionnel.

À quoi s'ajoutent :
- **le traitement des 42 000 créatures tient en quelques heures sur le CPU** ; s'il en faut davantage, on le dit ;
- **le fichier annexe reste petit** : au plus quelques centaines de Mo ;
- **mêmes os sur le test** : les créatures de test sont étendues par la même procédure, déterministe, avant de générer. Pour une créature nouvelle, la machine aura donc besoin du rig étendu, qui vient de ses parents.

## 5. Laissé au constructeur

- **L'algorithme du squelette courbe.**
  - Les régions sont les points à plus d'une distance r du rig existant (0.25, ou une valeur choisie et justifiée par la planche), découpées en composantes connexes sur un graphe de voisinage.
  - Pour chaque région assez grande : une racine est rattachée à l'articulation existante la plus proche, puis on trace un axe, par exemple des centroïdes de niveaux de distance géodésique depuis la racine, avec scission aux embranchements.
  - On fixe aussi l'espacement des articulations et le nombre minimal de points par région.
- **L'échantillonnage renforcé** : facteur de sur-tirage des points des régions étendues dans `resample` (les points uniques restent ceux du cache, à 8192). On consigne la part effective de ces points dans les nuages d'entraînement.
- Comment l'augmentation traite les nouveaux os : longueurs, absences.
- La planche des rigs étendus.

## 6. Risques

- **Les squelettes courbes échouent sur les nappes larges** (ailes membraneuses, carapaces) : une nappe n'a pas d'axe unique. Parade : quelques branches en éventail, ou le rigger appris en second recours. Mesurer sur la planche des rigs.
- **Les os ajoutés ne se transmettent pas au mélange** : deux créatures n'ont pas les mêmes branches. C'est le problème du mélange de squelettes, qui relève de l'étape des chimères. Il est seulement noté ici.
- **Pas assez de points uniques** dans le cache pour les appendices fins. Si l'essai montre que c'est la limite, reconstruire le cache avec un tirage par la finesse sera l'étape suivante (hors de ce document).
