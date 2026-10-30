# Champs implicites attachés aux os : conception

Date : 2026-10-30. État de l'art : [`reports/État de l'art représentations nettes.md`](../../../reports/État%20de%20l'art%20représentations%20nettes.md).

## 1. Intention

L'utilisateur veut une « machine à chimères » : des créatures originales, nées du mélange de parents, dont les grandes parties se distinguent facilement. Le modèle actuel (`appendage_v1`, nuages de points par flow matching conditionné par le squelette) bute sur une limite générale, pas sur deux cas isolés :
- **les parties fines et proches fusionnent** : les antennes de l'insecte, mais aussi les jambes du robot ;
- **les formes à arêtes vives s'arrondissent** : la tête cubique du robot.

**Diagnostic (mesuré le 2026-10-30).** La surface générée est épaisse : environ 65 % des points sont à plus de 0.02 de la vraie surface. Tout ce qui est plus fin que cette épaisseur se remplit ou s'arrondit.

Les deux antennes ont bien chacune leur branche d'os, et leurs points sont générés (moins de 3 % perdus). C'est le flou qui comble l'espace entre elles.

Quatre pistes n'ont pas réduit ce flou :
- plus de pas d'intégration ;
- un nettoyeur appris ;
- des jetons de forme ;
- l'allègement de la densité des appendices. Ce test jetable a donné 38.2 % de parties lointaines perdues contre 26.1 %, pour un flou inchangé.

**Décision de l'utilisateur.** Le nuage de points n'est plus obligatoire, et le rendu est libre. La direction retenue est la piste 3 de l'état de l'art : la créature devient l'union de petits champs d'occupation, chacun attaché à un os, d'où l'on extrait une vraie surface. L'utilisateur a validé un **premier test comme point de décision** : un auto-encodeur par os, sans partie générative.

## 2. Buts, non-buts, anti-buts

**Buts du projet entier** (au-delà de ce document) :
- espaces nets entre parties proches ;
- arêtes vives quand la forme en a ;
- chimères par fusion de squelettes, avec des parties entières (règle de l'utilisateur, ci-dessous) ;
- génération dans le navigateur.

**Ce document couvre seulement le premier test.** Il doit répondre à la question : un champ par os, appris sur nos données, reconstruit-il des espaces nets et des arêtes vives là où les nuages actuels échouent ?

**Non-buts du premier test :**
- la partie générative (le modèle qui produit les codes des os à partir du squelette) ;
- les chimères ;
- l'export vers le navigateur.

Tout cela vient après, selon la décision.

**Anti-buts** (un résultat qui « marche » mais qui serait un échec) :
- Des coutures ou des trous visibles aux jonctions entre os : une créature en morceaux recollés viole la règle des chimères logiques.
- Un code global qui contourne les os. Ce serait refaire `axl_v4`, où le code écrasait le squelette.
- Un test qui réussit seulement sur l'insecte et le robot, en échouant ailleurs.

**Règle des chimères (utilisateur, pour la suite).** La forme finale doit être logique : ni débris, ni morceaux flottants, ni superpositions. Une demi-aile est acceptée si elle a l'air d'une vraie aile. À 90 % d'insecte, les antennes sont complètes ; à 10 %, il n'en reste rien.

## 3. Contraintes

- **Environnement Python :** uniquement `.venv` ; le Python système n'est jamais utilisé ni modifié. Pas de contournement SSL.
- **Calcul :** RTX 4060 (8 Go) en local, un seul job GPU à la fois. Kaggle gratuit (T4, fp16, sessions de 690 min, environ 30 h par semaine) ; l'outillage existe (`scripts/kaggle_job.py`, `scripts/kaggle_kernel.py`).
- **Confirmation préalable :** tout envoi vers un service extérieur, avec sa taille annoncée, et toute suppression de checkpoints.
- **Données :** Articulation-XL 2.0, relue depuis le miroir parquet par requêtes HTTP partielles (`data/axl/remote_parquet.py`), comme pour le cache des têtes (`data/axl/build_heads.py`). Les créatures gardent la normalisation et l'orientation du cache principal (`data/cache/axl`).
- **Os :** squelettes étendus par les os d'appendice (`data/axl/appendages.py`, annexe `<split>_appendages.npz`). L'utilisateur ne dessine jamais d'os.
- **Langue :** messages à l'utilisateur en français ; code et commentaires dans le style du dépôt (anglais).

## 4. Ce qui est décidé

**Décidé par l'utilisateur :**
- la direction des champs attachés aux os ;
- le premier test comme point de décision avant toute partie générative ;
- une capacité générale, jugée sur des créatures variées et pas seulement sur l'insecte et le robot.

**Mes choix, à vérifier par l'utilisateur :**

1. **Forme du champ.** L'occupation de la créature est une combinaison douce des champs des os, par exemple un max lissé ou un log-somme-exp sur les logits d'occupation. Chaque champ est évalué dans le repère local de son os : origine à l'articulation parente, axe le long de l'os, longueur normalisée. Chaque os a son code (petit vecteur) et partage un même décodeur. Le mélange doux évite les coutures ; le max garde les espaces vides entre deux os.
2. **Pas de code global dans le premier test.** Chaque os a seulement son code, éventuellement complété par celui de ses voisins immédiats pour les raccords. On vérifie ainsi que les os suffisent, et on évite le piège d'`axl_v4`.
3. **Encodeur.** Les codes des os sont calculés à partir des points de surface proches de chaque os, en lisant les points rattachés à cet os par la peau, y compris les os d'appendice. Le décodeur peut aussi être entraîné seul, avec des codes optimisés par créature (auto-décodeur à la DeepSDF), si c'est plus simple : le test porte sur la représentation, pas sur l'encodeur.
4. **Supervision.**
   - Occupation dedans/dehors sur des points tirés près de la surface et dans le volume. Pour les maillages mal fermés, elle est calculée par nombre d'enroulement généralisé (une nouvelle dépendance est acceptable si elle s'installe dans `.venv`).
   - Points de surface tirés en priorité sur les arêtes vives, comme le Sharp Edge Sampling de Dora : arêtes dont l'angle dièdre dépasse un seuil.
   - **Surfaces sans intérieur** (ailes, antennes, nageoires et capes en simple feuille, coques ouvertes). Elles sont épaissies en une coque fine plutôt qu'écartées : est « dedans » un point dont le nombre d'enroulement dépasse 0.5 **ou** qui est à moins d'une épaisseur τ de la surface (τ de l'ordre de 0.005 à 0.01 dans le repère normalisé, réglé par le constructeur). Écarter ces maillages retirerait justement les parties fines que le test étudie.
   - Seuls les maillages inutilisables malgré cela (sans faces, non finis) sont écartés et comptés. **Aucune des 60 créatures d'évaluation n'est retirée du score** : si l'une d'elles pose problème, l'épaississement s'applique à elle comme aux autres.
5. **Taille du test.**
   - Un sous-ensemble d'environ 2 000 créatures d'entraînement, tirées avec l'équilibre 70/30 animal/humanoïde, plus toutes les créatures d'évaluation.
   - **Budget de réglage (décidé par l'utilisateur) : 3 à 4 essais**, en local (environ 2 h chacun), avec un peu de Kaggle si nécessaire. Les essais font varier la taille du décodeur, la taille des codes et le raccord entre os, et chaque essai est consigné avec ses chiffres. Le test n'échoue qu'une fois ce budget épuisé sans atteindre les critères du §5 ; on s'arrête plus tôt dès qu'un essai les atteint.
   - La validation sert à choisir entre les essais : les créatures de validation de `measure_haze` (`--set val`). Le jeu d'évaluation n'est noté qu'une fois, sur l'essai retenu, pour ne pas régler sur lui.
   - Les nouvelles données vont dans un cache séparé, sans toucher à `data/cache/axl`.
6. **Créatures d'évaluation.** Les 60 créatures d'évaluation de `scripts/measure_haze.py` (`select_creatures(ds, 60, 0)`), qui incluent l'insecte `4d4e06ae` et le robot `6dfebcc9`, plus quelques créatures d'entraînement pour contrôler le surapprentissage.

## 5. Critères de décision du premier test

Pour chaque créature d'évaluation, le maillage est extrait du champ par marching cubes, puis on tire de sa surface les mêmes 8192 points que pour les nuages actuels. On compare ces points au nuage réel et au modèle `appendage_v1` (`data/cache/haze/kaggle058_eval_8192.npz`), avec les mesures existantes : `haze_stats` et `lost_stats` de `scripts/measure_haze.py`. Le flou `out>0.05` y est la part des points à plus de 0.05 de la vraie surface.

**Plafond de la représentation (mon choix).** Les nuages réels du cache sont tirés sur toutes les faces, y compris les surfaces cachées : intérieur des yeux, couches de vêtements empilées, faces internes. Une surface extraite d'un champ d'occupation n'en a que l'enveloppe extérieure, donc une partie des points réels sera « perdue » quelle que soit la qualité du modèle. Pour séparer ce qui vient de la représentation de ce qui vient de l'apprentissage, on calcule un **plafond** : le marching cubes de l'occupation exacte (celle de la supervision, à la même résolution), noté avec les mêmes mesures. On garde les nuages réels actuels comme référence, ce qui laisse la comparaison avec `appendage_v1` exacte.

**Le test réussit si les trois conditions chiffrées suivantes sont remplies :**

| mesure (60 créatures, taux sur tous les points ensemble) | `appendage_v1` | but |
|---|---|---|
| points à plus de 0.02 de la surface (`out>0.02`) | 65 % | **< 25 %** |
| parties perdues en tout | 29.0 % | **< 18 %**, ou, si le plafond lui-même dépasse 13 %, **au plus 5 points au-dessus du plafond** et sous 29.0 % |
| parties perdues loin du squelette | 26.1 % | ≤ 26.1 % |

**Et si les contrôles visuels passent.** Ce sont des conditions de réussite, pas des remarques. L'utilisateur juge sur une planche des créatures d'évaluation : réel, `appendage_v1`, maillage reconstruit et plafond.
- **L'insecte a deux antennes séparées.**
- **Le robot a des jambes séparées et une tête aux coins vifs.** Mesure scriptée : les coins sont les 8 sommets de la boîte englobante des points réels de la tête (`y > 0.42` pour `6dfebcc9`). Le point reconstruit le plus proche de chaque coin doit en être à moins de 0.04. Le nuage réel est à 0.024–0.044, et `appendage_v1` à 0.025–0.101.
- **Aucune couture visible aux jonctions des os.**

Si les chiffres passent mais qu'un contrôle visuel échoue, le test échoue.

**Lecture des résultats :**
- **Échec :** si la reconstruction elle-même n'atteint pas ces buts, la piste ne vaut pas sa partie générative. On s'arrête et on en reparle.
- **Réussite :** l'étape suivante est un nouveau document pour la partie générative (codes des os générés à partir du squelette), puis les chimères et le navigateur.

## 6. Laissé au constructeur

- L'architecture exacte du décodeur, la taille des codes et le mélange doux précis.
- La résolution du marching cubes pour l'évaluation : assez fine pour ne pas arrondir les coins par elle-même.
- Le seuil d'angle des arêtes vives, et le nombre de points d'occupation par créature.
- La bibliothèque du nombre d'enroulement, et le traitement des maillages rejetés.
- Le choix entre le local et Kaggle pour l'entraînement du test.
