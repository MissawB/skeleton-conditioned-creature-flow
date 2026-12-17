# État des lieux : ce qui empêche d'obtenir des têtes et des visages nets

Date : 2026-12-09. Branche : `feat/bone-fields`, après le commit dbba8a1.

**Question.** Les deux méthodes de fusion des têtes essayées le 2026-12-09 butent sur le même obstacle : aucun modèle du projet ne dessine une tête nette (voir [`État de l'art fusion des têtes.md`](État%20de%20l'art%20fusion%20des%20têtes.md), §10). Qu'est-ce qui bloque, et quelles expériences essayer ensuite ?

Trois questions précises :
1. Pourquoi le modèle de tête dense `head_trial3` n'a-t-il pas atteint le seuil (écart 0,0235 pour 0,018) : données, capacité, conditionnement ou métrique ?
2. Les champs par os de l'essai 14 rendent-ils une tête nette chez un parent seul ?
3. Quelles 2 ou 3 expériences, chiffrées en heures Kaggle, peuvent produire une tête nette utilisable pour les chimères ?

**Méthode.** Aucun entraînement ni calcul GPU n'a été lancé pour ce rapport. Il s'appuie sur :
- les résultats consignés dans `docs/resultats.md` (passe visage, nettoyeur) ;
- les journaux `.superpowers/sdd/2026-11-04-generateur-codes-os/progress.md` ;
- le bilan de l'auto-encodeur et le rapport sur la fusion des têtes ;
- une relecture, sur CPU, des têtes déjà sauvegardées par le passage Kaggle v12 (`build/kaggle_heads_regen/out/heads_regen/heads.json` et `heads_heads.npz`) ;
- les planches `docs/axl/plate_head_trial3.png` et `build/kaggle_heads_regen/compare.png`.

## En bref

1. **`head_trial3` échoue d'abord pour deux raisons : son conditionnement, et le nuage de points lui-même.** Les données et la métrique ne pèsent que peu.
   - **La métrique est juste.** Appris par cœur sur 100 têtes, le modèle descend à 0,0117, sous le seuil. L'essai 3 (0,0235) se situe à mi-chemin entre ce plancher et la tête d'une autre créature (0,040). La métrique mesure donc bien le flou et la tête moyenne.
   - **Le conditionnement a été la cause principale de l'essai 2** : avec la tête de la créature, l'écart est de 0,012, contre 0,028 avec une autre tête. Le code propre aux têtes en a corrigé une partie (0,0276 → 0,0235). Mais ce code de 64 nombres écrase désormais le squelette (sensibilité 0,06), et il faudrait de toute façon inventer comment le mélanger pour une chimère.
   - **Le reste est le flou des nuages de points générés, commun à tous les modèles de points du projet.** On le voit au même endroit dans `axl_v4` et `appendage_v1`. Il ne bouge ni avec 50 pas d'intégration (gain de 0,0003), ni avec le nettoyeur, ni avec le cache dense.
   - **La capacité reste une inconnue secondaire** : 6 M de paramètres, 3 époques, et une perte qui descendait encore.
2. **Oui : chez un parent seul, les champs par os de l'essai 14 rendent une tête nette.** Le flou vient bien du générateur, pas de la représentation. Mesures relues sur les 14 couples du §10, aux poids 100/0 et 0/100 :
   - **Distance de Chamfer à la vraie tête du parent :** 0,0148 pour la fusion directe (les champs de l'essai 14), contre 0,044 pour le SDEdit global d'`appendage_v1` et 0,051 pour la tête régénérée seule (t0 = 0,2).
   - **Points posés à plus de 0,02 de la vraie tête :** 2 %, contre 37 à 43 %.
   - **Sur la planche,** le museau et les oreilles du chien, la trompe de l'éléphant et les cornes sont conservés.
   - **Réserve importante :** ces champs sont des reconstructions, dont les codes ont été affinés sur le parent lui-même. C'est ce qu'un générateur pourrait atteindre au mieux, pas ce qu'il produit.
3. **Le seul générateur qui travaille sur cette représentation, `code_flow` (époque 300), n'a jamais été mesuré sur la tête.** Il donne des humanoïdes propres, plus nets qu'`appendage_v1`, mais il casse les animaux en morceaux flottants.
4. **Recommandation, classée du moins cher au plus cher :**
   - **E1, environ 1 h 30 de Kaggle.** Mesurer les têtes de `code_flow` tel qu'il est, à côté de ses cibles (essais 15 et 14) et d'`appendage_v1`.
   - **E2, environ 3 h.** Affiner `code_flow` en donnant plus de poids aux jetons de la tête.
   - **E3, environ 7 h.** Entraîner un générateur de codes réservé au sous-arbre de la tête.
   - **Ne pas relancer le modèle de tête dense en nuage de points.**
5. **Résultat (§11 à §23, 2026-12-13) : des têtes nettes sur des créatures jamais vues, sans entraînement.** On donne les points de la tête à l'encodeur des champs de l'essai 15, puis on décode à la résolution 256. Sur 52 créatures de validation : 87 % de têtes reconnues et un Chamfer de 0,033, contre 90 % et 0,032 pour la cible, et 71 % et 0,062 pour le meilleur générateur de tête.
   - **Tous les générateurs par flot plafonnent entre 60 et 71 %** (§11 à §19), même sur des créatures apprises.
   - **La cause est trouvée (§20 à §22).** Les latents des ancres portent le détail. Le flot n'en tire que des versions plausibles, pas celles de la créature : il ne fait pas mieux que la moyenne des données. L'encodeur, lui, les lit directement dans les points.
   - **Ce qui reste à décider (utilisateur) :** où brancher ce chemin dans le pipeline. Pour une génération sans points de tête, il faudrait générer les points avant de les encoder.

---

## 1. Pourquoi `head_trial3` n'a pas atteint le seuil

### 1.1 Ce qui a été mesuré

La passe visage (étape 2b) est un second `CreatureDiT` de 6 M de paramètres. Il génère 2 048 points dans une boule de rayon 0,25 autour de l'articulation nommée « tête », ramenée à l'échelle unité (`configs/head_config.yaml`, `pipeline/face_pass.py`).

**La métrique** (`face_pass.head_gap`, `scripts/evaluate_head.py`) : pour chaque point généré dans le rayon, on prend la distance au plus proche point réel. Les points réels viennent du cache dense, avec 8 192 points de maillage par tête. On garde la médiane de ces distances, calculée sur 200 créatures de test, à l'échelle de la créature. Le seuil de 0,018 était fixé dans la spécification (`docs/superpowers/specs/2026-10-27-etape2b-passe-visage-design.md`).

| Écart médian dans la tête | Valeur |
|---|---|
| Une boule uniforme | 0,047 |
| La vraie tête d'une autre créature | 0,040 |
| `head_trial` (code du corps, cache à 200-300 points) | 0,032 |
| `axl_v4`, corps entier | 0,028 |
| `head_trial2` (code du corps, têtes denses) | 0,028 |
| **`head_trial3` (code propre aux têtes)** | **0,0235** |
| `head_trial3`, 50 pas au lieu de 10 | 0,0232 |
| *Seuil* | *0,018* |
| Surapprentissage sur 100 têtes, sur sa propre tête | 0,0117 |

### 1.2 Les quatre causes possibles, une à une

**La métrique : pas en cause.**
- Elle sépare bien les cas : boule 0,047, tête d'une autre créature 0,040, tête apprise par cœur 0,0117. Le seuil de 0,018 est donc atteignable, et le surapprentissage le prouve.
- Elle a deux limites, sans effet sur ce verdict :
  - **elle ne regarde que dans un sens**, du généré vers le réel. Elle punit le flou mais pas une partie manquante ;
  - **elle prend une médiane**, et un visage tient dans peu de points. Une tête juste dans l'ensemble, mais sans yeux ni bouche, peut passer.
- Pour la suite, il faudra lui ajouter le sens réel → généré, comme le font déjà les mesures `lost` et `chamfer` des champs.

**Les données : une cause secondaire.**
- Densifier n'a presque rien changé : de 0,032 à 0,028 entre l'essai 1 et l'essai 2, autant que `axl_v4`. La densité du cache n'était donc pas le verrou.
- En revanche, **le recadrage à rayon fixe mélange des objets très différents.** Sur la planche de l'essai 3, la colonne « réel » montre des chapeaux, des cols, des épaules, des ailes et des bols autant que des visages. Un rayon de 0,25 à l'échelle de la créature prend les épaules d'un petit crâne et coupe une grosse tête.
- Cette diversité pousse le modèle vers une tête moyenne, mais elle n'explique pas le flou autour de la surface.

**Le conditionnement : la cause principale, corrigée seulement en partie.**
- **Essai 2.** Sur 100 têtes d'entraînement, le modèle reproduit à 0,012 la tête de la créature et à 0,028 celle d'une autre. Il sait donc dessiner une tête précise si on lui dit laquelle, mais le code du corps ne le lui dit pas.
- **Essai 3.** Le code propre aux têtes gagne 0,004 (0,0276 → 0,0235). Les têtes se différencient sur la planche (larges et plates, ou rondes), mais elles restent diffuses et sans détails.
- **Deux défauts restent :**
  - le code de 64 nombres domine le squelette local (sensibilité 0,06). Le squelette de tête de l'enfant ne guiderait donc presque plus la forme ;
  - un code global se mélange mal. C'est le piège déjà vu avec `axl_v4`, et le mélange des codes de tête pour une chimère restait à inventer (spécification du 2026-12-09, tableau des approches).

**La capacité et la durée d'entraînement : une inconnue, mais pas le verrou.**
- L'essai a été arrêté au stade de l'essai court : 3 époques, 50 min, une perte de 0,155 → 0,080 qui descendait encore, et 6 M de paramètres. Un entraînement complet aurait gagné quelque chose.
- Mais le flou est le même dans tous les modèles de points du projet, à toutes les tailles essayées :
  - `axl_v4` a 34,7 % de ses points à plus de 0,05 de la surface ;
  - `appendage_v1` a 59,5 % de ses points à plus de 0,02 (bilan de l'auto-encodeur, §1) ;
  - 50 pas d'Euler ne gagnent que 0,0003 sur la tête : le flou est appris par le modèle ;
  - le nettoyeur prend ce flou pour de la surface, parce que c'est une couche dense et cohérente (`docs/resultats.md`, nettoyeur).
- Ces quatre constats portent sur des modèles différents. Ils désignent le générateur de nuage de points, plus que la taille d'un modèle en particulier.

**Verdict.**
- **Le conditionnement explique l'écart entre l'essai 2 et le plancher du surapprentissage.**
- **Le flou des nuages générés fixe un plafond que l'essai 3 n'aurait sans doute pas franchi en allongeant l'entraînement.** C'est une déduction : aucun entraînement complet n'a été fait.
- **Les données expliquent en partie la tête moyenne, et la métrique n'est pas en cause.**

## 2. Les champs par os de l'essai 14 chez un parent seul

### 2.1 Mesure relue sur les têtes sauvegardées

Le passage Kaggle v12 (§10 du rapport sur la fusion des têtes) a sauvegardé :
- la tête de chaque parent, amenée rigidement sur l'os de tête de l'enfant ;
- la tête de chaque enfant, pour chaque méthode et chaque poids.

Aux poids 100/0 et 0/100, l'enfant est un parent seul :
- **la fusion directe** se réduit à décoder les champs de l'essai 14 de ce parent, avec ses codes affinés (50 pas, pénalité 1,0) ;
- **le SDEdit** est le nuage d'`appendage_v1` redessiné à partir de ce parent.

Comparer ces têtes à la vraie tête du parent revient donc à comparer **la représentation par champs** et **le générateur de points**, sur exactement les mêmes créatures.

**Distance de Chamfer** (somme des deux sens, comme dans `heads.json`), sur 28 têtes de parent seul :

| Méthode | Chamfer à la tête du parent (médiane) | Part perçue du parent | Morceaux (vraie tête : 5,0) |
|---|---|---|---|
| **Fusion directe = champs de l'essai 14** | **0,0148** | **0,920** | 5,4 |
| SDEdit global d'`appendage_v1`, t0 = 0,3 | 0,0438 | 0,815 | 1,8 |
| Tête seule régénérée, t0 = 0,2 | 0,0510 | 0,794 | 2,0 |
| Tête seule régénérée, t0 = 0,5 | 0,0299 | 0,860 | 2,9 |

**Distances dans un seul sens** (calcul CPU fait pour ce rapport), sur 24 têtes : deux couples partagent le même premier parent, et leurs clés se recouvrent dans le fichier.

| Méthode | Généré → réel, médiane | Points générés à plus de 0,02 | Réel → généré, médiane | Points réels perdus (plus de 0,03) |
|---|---|---|---|---|
| **Champs de l'essai 14** | **0,0047** | **2,0 %** | **0,0048** | **2,7 %** |
| SDEdit global, t0 = 0,3 | 0,0165 | 37,4 % | 0,0181 | 21,2 % |
| Tête seule, t0 = 0,2 | 0,0171 | 43,0 % | 0,0201 | 30,0 % |
| Tête seule, t0 = 0,5 | 0,0104 | 13,4 % | 0,0141 | 9,0 % |

Repère : deux moitiés d'un même vrai nuage de tête sont à 0,0066 l'une de l'autre en médiane.

**Lecture :**
- **Les champs collent à la vraie tête au niveau de l'espacement des points.** Leur écart généré → réel (0,0047) est sous celui de deux moitiés du vrai nuage, car la comparaison se fait au nuage réel complet.
- **`appendage_v1` est 3 à 4 fois plus loin.** Plus du tiers de ses points flottent à plus de 0,02 de la tête, et il perd 21 à 30 % de sa surface.
- **Le nombre de morceaux confirme ce qu'on voit :**
  - les champs gardent les oreilles et les cornes en morceaux séparés (5,4, contre 5,0 pour la vraie tête) ;
  - le SDEdit soude tout en un ou deux blocs.
- **Sur la planche** (`build/kaggle_heads_regen/compare.png`, colonnes « fusion directe 100-0 » et « 0-100 ») :
  - le museau et l'oreille du chien, la trompe de l'éléphant et les cornes du mouton sont nets ;
  - les mêmes têtes passées par `appendage_v1` sont des sacs de points sans museau ni oreille.

Ces distances ne sont qu'indicatives à côté du 0,0235 de `head_trial3`. Les créatures diffèrent (14 couples d'animaux contre 200 créatures de test), et la zone aussi (os de tête contre boule de rayon 0,25). L'ordre est pourtant net :

| Ordre | Modèle | Généré → réel |
|---|---|---|
| 1 | Champs de l'essai 14 | 0,005 |
| 2 | `appendage_v1` | 0,010 à 0,017 |
| 3 | `head_trial3` | 0,0235 |

### 2.2 Ce que la mesure ne dit pas

- **Ce sont des reconstructions, pas des générations.** Les codes affinés utilisent l'occupation du parent lui-même. C'est le plafond d'un générateur de codes.
  - Avec l'encodeur seul, l'essai 14 reste bien plus net qu'`appendage_v1` sur tout le corps : out>0,02 de 0,243, contre 0,145 affiné et 0,595 pour `appendage_v1` (journal du 2026-11-05).
  - Sa tête n'a pas été mesurée à part.
- **Un « visage » géométrique a une limite dans les données elles-mêmes.** Sur les vrais nuages, le museau, les oreilles, les cornes et le bec sont présents. En revanche, les yeux et la bouche sont souvent des textures et non de la géométrie. Une tête nette ne montrera donc pas toujours des yeux. Je le déduis des planches, sans l'avoir compté.
- **Le contrôle à 100/0 garde un plancher** (part perçue de 0,92), car le squelette de l'union diffère un peu de celui du parent (§5 du rapport sur la fusion des têtes).

### 2.3 Conclusion

**Le flou vient du générateur, pas de la représentation.** Les champs par os portent une tête nette, et `appendage_v1` l'efface. Il reste à savoir si un **générateur de codes** peut produire cette tête. Le seul qui existe, `code_flow`, n'a jamais été mesuré sur la tête.

## 3. Où en est le générateur de codes

Chiffres repris du journal `.superpowers/sdd/2026-11-04-generateur-codes-os/progress.md` :

| Essai | Réglages | out>0,02 | out>0,05 | lost | lost_far | Reconnaissance |
|---|---|---|---|---|---|---|
| Surapprentissage, 6 grands squelettes | 6 000 pas, environ 16 fois plus de pas par créature | 0,592 | 0,092 | 0,332 (1,29 × cibles) | 0,360 | — |
| Surapprentissage, 100 créatures, cibles de l'essai 15 | 384 × 8, 1 000 époques | 0,564 | 0,067 | 0,277 (1,86 × cibles) | 0,335 | 100 % |
| **`code_flow`, 3 682 créatures, validation (60)** | **cibles de l'essai 15, 5,8 h sur Kaggle** | **0,616** | **0,165** | **0,431** | **0,615** | **93,3 %** |
| Cibles de l'essai 15 (validation) | | 0,091 | 0,0002 | 0,115 | 0,232 | 98,3 % |
| `appendage_v1` (validation) | | 0,595 | 0,157 | 0,246 | 0,289 | 96,7 % |

**Planche du 2026-11-08 :**
- les humanoïdes sont propres et plus nets qu'avec `appendage_v1` ;
- deux tirages diffèrent tout en gardant la même créature ;
- les animaux se cassent en morceaux flottants.

**Diagnostic du 2026-11-05 sur CPU :** les jetons d'ancres, positions comme latents, sont les plus mal appris. Or les détails d'une tête loin des os (museau, oreilles, cornes) passent justement par les ancres.

**Deux faits rendent un générateur limité à la tête plus prometteur que le générateur du corps entier :**
- **Il travaille sur des objets bien plus petits.** Une tête compte de 5 à 15 os, contre environ 50 pour une créature entière. À temps égal, chaque créature reçoit donc beaucoup plus de pas d'entraînement. C'est le régime où le test sur 6 squelettes tenait la règle (1,29 contre 1,5). La durée d'entraînement était aussi plausible que la capacité pour expliquer l'échec à 100 créatures (journal du 2026-11-06).
- **Il peut reprendre les cibles de l'essai 14,** avec 16 ancres de 64 valeurs, plus nettes que celles de l'essai 15 (8 ancres de 32). Le budget en jetons d'une tête le permet, alors qu'il était trop lourd pour le corps entier.

## 4. Les expériences proposées, de la moins chère à la plus chère

Le quota Kaggle est de 30 h par semaine, avec des sessions de 690 min au plus. Les durées viennent des passages comparables du journal. Rien ne sera envoyé sur Kaggle sans l'accord de l'utilisateur.

### E1. Mesurer les têtes du générateur de codes existant (environ 1 h 30, sans entraînement)

- **Quoi :**
  - générer avec `code_flow` (époque 300, déjà entraîné) les têtes de deux groupes de créatures :
    - les 60 créatures de validation, qui ont des têtes nommées ;
    - les parents des 14 couples relus, s'ils sont hors de l'entraînement ; sinon, des créatures de test qui ont une tête nommée ;
  - les mesurer avec `head_measure` sur la zone de tête, avec les mêmes chiffres qu'au §2 : Chamfer, distances dans les deux sens, morceaux, part perçue ;
  - placer à côté, sur les mêmes créatures, les cibles de l'essai 15, les cibles de l'essai 14 et `appendage_v1` tiré du bruit ;
  - produire une planche zoomée des têtes.
- **Pourquoi d'abord :** c'est la seule inconnue qui décide de la suite, et elle ne demande que de l'inférence.
  - Le code existe déjà : `eval_code_flow`, `head_plates`, `head_measure`.
  - Il ne faut qu'un petit script qui branche les têtes générées sur les mesures de tête.
- **Coût :** la validation de `code_flow` avait pris environ 2 h sur la carte locale pour 60 créatures et tout le corps. Sur la tête seule et une T4, je compte 1 h à 1 h 30 de Kaggle. C'est une estimation, à confirmer sur les 10 premières créatures.
- **Ce qui décide la suite :**
  - **Têtes nettes et fidèles :** Chamfer médian sous 0,025, points générés à plus de 0,02 sous 15 %, et museau et oreilles visibles sur la planche. La représentation et le générateur suffisent : on revient à la fusion des têtes avec un générateur de codes, ce qui sort de ce chantier.
  - **Têtes nettes mais fausses ou cassées :** des morceaux flottants, ou la tête d'une autre créature. On passe à E2.
  - **Têtes aussi floues qu'`appendage_v1` :** on passe directement à E3.

### E2. Affiner `code_flow` en donnant plus de poids à la tête (environ 3 h, et 1 h de mesure)

- **Quoi :** reprendre `code_flow` (époque 300) pendant environ 100 époques, avec deux changements :
  - **la perte est multipliée par 4 sur les jetons de la tête et sur leurs ancres** ;
  - **le taux d'apprentissage est remonté,** car la perte de l'entraînement complet stagnait quand ce taux arrivait à zéro.
  - Le reste ne change pas : mêmes cibles, même réseau. Puis on refait la mesure d'E1.
- **Ce qu'elle teste :** l'échec vient-il du budget de pas et de poids sur des jetons rares (5 à 15 os de tête sur environ 50), ou bien du générateur lui-même ?
- **Coût :** 300 époques avaient pris 5,8 h, donc 100 époques en prennent environ 2 h. Avec le chargement et une marge, cela fait 3 h, plus 1 h pour la mesure d'E1.
- **Réussite si :** les critères d'E1 sont tenus, sans recul du corps : `lost` en validation sans hausse de plus de 10 %.
- **Risque :** les cibles de l'essai 15 sont plus douces que celles de l'essai 14, ce qui plafonne le gain. Si E1 montre que les cibles de l'essai 15 sont déjà floues sur la tête, il faut sauter à E3.

### E3. Un générateur de codes réservé à la tête (environ 7 h : 1 h de cibles, 5 h d'entraînement, 1 h de mesure)

- **Quoi :** c'est la passe visage refaite dans l'espace des codes, au lieu des nuages de points.
  - Un `BoneCodeFlow` apprend seulement les jetons du sous-arbre de la tête : la zone de `head_measure`, plus un os de cou pour le raccord.
  - Il est conditionné par le squelette local de cette zone.
  - Ses cibles sont **les codes affinés de l'essai 14** (16 ancres de 64 valeurs).
  - La sortie passe par le décodeur de l'essai 14, qui est net par construction, et remplace les champs de la tête dans la fusion.
- **Ce qui le rend utilisable pour les chimères :**
  - la tête est un ensemble de codes d'os sur le squelette fusionné, et non un nuage à recoller au cou ;
  - le décodeur et la fusion directe existants s'appliquent tels quels.
  - La méthode de fusion elle-même (bruiter puis débruiter les jetons de la tête mélangée, ou mélanger des codes de tête) sera à choisir après. Ce n'est pas l'objet de cette expérience.
- **Coût :**
  - **Les cibles :** l'essai 14 n'a de cibles affinées que pour les 100 créatures du test de surapprentissage. Les cibles complètes de l'essai 15 ont pris 8,3 s par créature sur le PC. Limiter l'affinage aux os de la tête, environ un cinquième des os, devrait le ramener à 1 h environ sur Kaggle pour 3 682 créatures. C'est une estimation : l'affinage doit garder le décodeur sur toute la zone de tête.
  - **L'entraînement :** environ 5 h, dans une seule session. Avec 5 fois moins de jetons par créature, on obtient au moins 3 fois plus d'époques qu'en 5,8 h sur le corps entier.
  - **La mesure :** 1 h, comme pour E1.
- **Réussite si :** sur des créatures de test qui ont une tête nommée, deux conditions sont tenues :
  - **la netteté :** Chamfer à la vraie tête sous 0,025, et points à plus de 0,02 sous 15 % ;
  - **la reconnaissance :** la tête est reconnue au plus proche voisin parmi les vraies têtes à 80 % au moins.
- **Garde-fou :** comme pour `code_flow`, d'abord un test de surapprentissage sur 100 têtes, environ 1 h, compris dans les 5 h. Si `lost` sur ces têtes dépasse 1,5 fois celui des cibles, on s'arrête.

### Ce qui est écarté

| Piste | Raison |
|---|---|
| Reprendre `head_trial3` en entraînement complet (8 époques, environ 2 h 15) | Le flou des nuages générés est commun à tous les modèles de points (§1.2). Le mieux attendu reste au-dessus de ce que les champs donnent déjà en reconstruction. |
| Nettoyer les têtes après coup | Déjà réfuté sur le corps : le nettoyeur prend le flou pour de la surface. |
| Plus de pas d'intégration | Gain de 0,0003 entre 10 et 50 pas. |
| Une nouvelle méthode de fusion des têtes | Décision de l'utilisateur du 2026-12-09 : rien avant d'avoir un modèle qui dessine des têtes nettes. |

## Recommandation classée (avis du rédacteur)

| Rang | Expérience | Heures Kaggle | Ce qu'elle tranche |
|---|---|---|---|
| **1** | **E1. Mesurer les têtes de `code_flow`** et de ses cibles, sans entraînement | **environ 1 h 30** | Un générateur de codes donne-t-il déjà une tête nette ? Choisit entre E2 et E3. |
| 2 | E2. Affiner `code_flow` avec plus de poids sur la tête | environ 3 h, plus 1 h de mesure | Est-ce un manque de pas sur des jetons rares ? |
| 3 | E3. Générateur de codes réservé à la tête, cibles de l'essai 14 | environ 7 h | La passe visage dans une représentation nette, prête pour les chimères |

Je recommande de **lancer E1 d'abord**. Elle ne coûte qu'un petit script et une session courte, et c'est elle qui choisit entre E2 et E3. Si le quota de la semaine le permet, E1 et le test de surapprentissage d'E3 (environ 1 h) peuvent partir dans la même session. Ce test est le seul morceau d'E3 qui ne dépend pas d'E1.

**Le point clé de ce rapport** : la représentation par champs sait déjà dessiner une tête nette, avec un écart à la vraie tête trois fois plus petit qu'`appendage_v1`. Le travail à faire porte donc sur le générateur de codes, appliqué à la tête, et non sur un nouveau modèle de points ni sur une nouvelle méthode de fusion.

## Sources internes

- `docs/resultats.md` : passe visage (essais 1 à 3) et nettoyeur de surface.
- `docs/superpowers/specs/2026-10-27-etape2b-passe-visage-design.md`, avec l'avenant du code propre aux têtes.
- `reports/État de l'art fusion des têtes.md`, §5, §9 et §10.
- `reports/Bilan auto-encodeur champs par os.md` : essais 12 à 15, contrôles du générateur de codes.
- `.superpowers/sdd/2026-11-04-generateur-codes-os/progress.md` : entraînement complet et validation de `code_flow`.
- `build/kaggle_heads_regen/out/heads_regen/heads.json` et `heads_heads.npz` (Kaggle v12), relus sur CPU pour le §2.1.
- Planches : `docs/axl/plate_head_trial3.png`, `build/kaggle_heads_regen/compare.png`.

## 5. Résultats d'E1 : les têtes de `code_flow` (2026-12-09, sur CPU, sans Kaggle)

**Ce qui a été fait.**
- Il n'a fallu ni GPU ni Kaggle. La validation de `code_flow` du 2026-11-08 avait déjà sauvegardé ses nuages : un tirage généré, les cibles de l'essai 15 et le contrôle sans code de forme (`build/local_t15_full/val.npz`). Le nuage d'`appendage_v1` et le vrai nuage de chaque créature étaient aussi déjà sauvegardés (`data/cache/haze/kaggle058_val_8192.npz`). Tous les nuages ont 8 192 points.
- `scripts/head_code_flow.py` y découpe la tête de chaque créature : ce sont les points les plus proches des os qui partent de `own_head_top`, comme dans `head_measure`. Il compare ensuite chaque tête à la vraie.
- **Une mesure a été ajoutée : l'épaisseur.** Pour chaque point, on prend ses 16 voisins et leur étalement le long de leur axe le plus mince, puis la médiane sur la tête. Elle vaut presque 0 sur une surface mince et grandit avec l'épaisseur de la couche floue. Elle ne dépend pas de la justesse de la forme : elle sépare « net » de « juste », ce que les distances ne font pas.
- **8 créatures sur 60 sont écartées** : leur zone de tête couvre tout le corps (6 cas), ou bien elles n'ont presque pas de points de tête (2 cas).
- Sorties : `build/local_heads_code_flow/val.json` et la planche `val.png`.

**Résultats** (52 créatures, médianes ; les morceaux sont des moyennes) :

| | Chamfer à la vraie tête | Généré → réel | Points à plus de 0,02 | Réel → généré | Points réels perdus (plus de 0,03) | Épaisseur | Morceaux | Reconnaissance de la tête |
|---|---|---|---|---|---|---|---|---|
| Vraie tête | — | — | — | — | — | 0,0036 | 4,4 | — |
| Cibles de l'essai 15 | **0,032** | **0,013** | **13 %** | **0,014** | **8 %** | 0,0022 | 4,6 | **90 %** |
| **`code_flow`, généré** | 0,069 | 0,027 | 66 % | 0,029 | 48 % | **0,0025** | 5,0 | 58 % |
| `code_flow`, sans code de forme | 0,070 | 0,029 | 68 % | 0,029 | 48 % | 0,0025 | 4,7 | 54 % |
| `appendage_v1` | 0,051 | 0,024 | 58 % | 0,018 | 22 % | 0,0087 | 1,6 | 64 % |

Par groupe, le Chamfer de `code_flow` vaut 0,071 chez les animaux (30 créatures) et 0,051 chez les humanoïdes (22). Ceux d'`appendage_v1` valent 0,056 et 0,042. L'épaisseur ne change pas d'un groupe à l'autre.

**Lecture :**
- **Les têtes de `code_flow` sont nettes.**
  - Leur épaisseur (0,0025) est celle des cibles (0,0022), et 3,5 fois plus faible que celle d'`appendage_v1` (0,0087).
  - Elles gardent leurs morceaux (5,0, contre 4,4 pour la vraie tête), alors qu'`appendage_v1` soude la tête en 1 ou 2 blocs.
  - Sur la planche, les contours sont francs : oreilles du hibou 9e47c14f et du 825e7ddb, corne du cd9dfd37, casquette du b80a1870.
- **Mais elles sont fausses.**
  - Elles perdent 48 % de la vraie tête, contre 8 % pour les cibles et 22 % pour `appendage_v1`.
  - Elles ne sont reconnues parmi les vraies têtes qu'à 58 %, contre 90 % pour les cibles et 64 % pour `appendage_v1`.
  - Sur la planche, on voit des oreilles mal placées, des cornes de trop et des crânes déformés.
- **Le code de forme ne sert presque à rien.** Sans lui, les chiffres restent les mêmes (Chamfer 0,070 contre 0,069, reconnaissance 54 % contre 58 %). Le générateur dessine une tête plausible pour le squelette, pas celle de la créature. C'est le même défaut que celui de la passe visage à l'essai 2 (§1.2).
- **Les cibles de l'essai 15 suffisent.** Elles sont nettes et fidèles (Chamfer 0,032, 90 % de reconnaissance). Le défaut est dans le générateur, pas dans ses cibles. Les chiffres ne se comparent pas directement au 0,0148 du §2 : la vraie tête n'a ici qu'environ 900 points, contre plus de 4 000 dans les mesures des couples.

**Verdict selon la règle d'E1 : têtes nettes mais fausses, on passe donc à E2.**
- La netteté est acquise dès qu'on génère des codes plutôt que des points. Ce qui manque, c'est la fidélité, et surtout l'usage du code de forme.
- **Cela nuance E2.** Donner plus de poids aux jetons de la tête aidera à apprendre leurs détails. Mais rien n'indique que le générateur se servira mieux de son code. E2 doit donc mesurer aussi l'écart avec et sans code. S'il reste nul, il faudra travailler le conditionnement (code de forme plus fort, ou guidage sans classifieur sur le code) avant E3.

**Recommandation mise à jour :**
1. **E2 (environ 3 h de Kaggle, plus la mesure, qui se fait maintenant sur CPU avec `head_code_flow.py`).** Il faut d'abord relancer `eval_code_flow.py` sur le nouveau point de reprise pour sauvegarder les nuages. Critères : Chamfer sous 0,045 (sous `appendage_v1`), reconnaissance d'au moins 75 %, épaisseur sous 0,004, et un écart net avec le contrôle sans code.
2. E3 seulement si E2 apprend les détails sans utiliser le code, ou si E2 échoue : la tête générée seule laisse plus de pas, et plus de poids au code, par créature.

## 6. Préparation d'E2 (2026-12-09, rien n'est encore envoyé)

**Changements de code :**
- `BoneCodeFlow.loss(batch, head_weight)` : l'erreur de chaque os de tête compte `head_weight` fois. C'est une moyenne pondérée des erreurs par os, identique à la perte d'origine pour un poids de 1 (testé).
- `CodeDataset(head_masks=True)` donne, pour chaque créature, les os de sa tête : `own_head_top` et tout ce qui pend dessous, comme dans `head_measure`. Aucune tête n'est retenue quand la zone couvre plus de 60 % des os. Sur 300 créatures d'entraînement tirées au hasard, une tête est trouvée chez 92 % d'entre elles (88 % des animaux, 97 % des humanoïdes). Elle compte environ 9 % de leurs os. Le calcul prend environ 30 ms par créature, soit 2 min au chargement.
- `train_code_flow.py` : `training.init_from` part des poids d'un autre entraînement, avec un optimiseur et un calendrier neufs. `training.head_weight` règle le poids de la tête.
- `eval_code_flow.py --skip-targets` ne recalcule pas les surfaces des cibles, qui ne changent pas. `head_code_flow.py` ignore toute source absente.

**Réglages** (`configs/code_flow_head.yaml`) :
- on part de `code_flow` à l'époque 300 ;
- poids de tête de 4 : la tête pèse alors environ 28 % de la perte ;
- 100 époques, avec un taux d'apprentissage de 1e-4 en cosinus ;
- mêmes cibles (essai 15) et même réseau qu'avant.

**Noyau Kaggle** (`creature-gpu-run`, avec les jeux déjà en ligne, y compris `axl-code-targets`) :
1. `train_code_flow.py --config configs/code_flow_head.yaml --mixed-precision fp16 --max-minutes 150` : environ 2 h, au rythme mesuré de 5,8 h pour 300 époques ;
2. `eval_code_flow.py --set val --draws 1 --no-z --skip-targets` sur le dernier point de reprise : environ 1 h 15 (estimation) ;
3. `head_code_flow.py` sur les nuages produits : quelques minutes, sur CPU.

Il faut prévoir environ 3 h 30, avec un plafond de 330 min. Aucune nouvelle donnée n'est à envoyer : seul le paquet de code part, avec les points de reprise `code_flow/model_epoch_300.pt` et `fields_trial15/model_epoch_080.pt`.

**Critères :**
- Chamfer de tête sous 0,045 ;
- reconnaissance d'au moins 75 % ;
- épaisseur sous 0,004 ;
- un écart net entre la génération avec et sans code ;
- un corps qui ne recule pas : `lost` en validation sans hausse de plus de 10 % par rapport à 0,431.

## 7. Résultats d'E2 (2026-12-10, Kaggle, noyau v13)

**Ce qui a tourné :**
- 100 époques d'affinage, avec un poids de tête de 4. Une tête a été trouvée chez 3 330 des 3 682 créatures d'entraînement.
- La perte est passée de 0,483 à la première époque à 0,433 à la dernière, avec un taux d'apprentissage arrivé à zéro.
- Puis l'évaluation sur les 60 créatures de validation, et la mesure des têtes.
- Le tout a pris 2 h 58 de GPU : 2 h 15 d'entraînement et 42 min d'évaluation. Les trois commandes ont réussi.
- Sorties : `build/kaggle_e2/out/out/` (`val.json`, `heads_val.json`, `heads_val.png`, points de reprise `code_flow_head/`).

**Têtes** (52 créatures, mêmes réglages qu'au §5) :

| | Chamfer | Généré → réel | Points à plus de 0,02 | Points réels perdus (plus de 0,03) | Épaisseur | Reconnaissance de la tête |
|---|---|---|---|---|---|---|
| `code_flow`, époque 300 (§5) | 0,069 | 0,027 | 66 % | 48 % | 0,0025 | 58 % |
| **E2, généré** | **0,067** | **0,025** | **62 %** | **46 %** | **0,0025** | **60 %** |
| E2, sans code de forme | 0,068 | 0,027 | 65 % | 45 % | 0,0026 | 60 % |
| `appendage_v1` | 0,051 | 0,024 | 58 % | 22 % | 0,0086 | 65 % |
| Cibles de l'essai 15 (§5) | 0,032 | 0,013 | 13 % | 8 % | 0,0022 | 90 % |

**Corps entier** (validation, 60 créatures) :

| | `lost` (calculé sur tous les points mis ensemble) | out>0,05 | Reconnaissance |
|---|---|---|---|
| Époque 300 | 0,431 | 0,165 | 93,3 % |
| E2 | 0,423 | 0,166 | 96,7 % |
| E2 sans code de forme | 0,445 | 0,206 | 95,0 % |

**Critères :**
- Chamfer de tête sous 0,045 : **non** (0,067).
- Reconnaissance de la tête d'au moins 75 % : **non** (60 %).
- Épaisseur sous 0,004 : **oui** (0,0025).
- Écart net avec le contrôle sans code de forme : **non** (Chamfer 0,067 contre 0,068, même reconnaissance de la tête).
- Corps sans recul : **oui** (`lost` passe de 0,431 à 0,423, reconnaissance de 93 % à 97 %).

**Lecture :**
- **Le poids de tête n'apporte presque rien sur la tête** : 0,002 de Chamfer et 2 points de reconnaissance. Le corps ne recule pas, et sa reconnaissance gagne même 3 points.
- **Sur la planche (`heads_val.png`), la tête générée et celle sans code de forme sont presque identiques ligne par ligne,** à partir du même bruit. Le générateur dessine la même tête, que le code soit là ou non.
- **La tête n'est donc pas mal apprise faute de poids : le code de forme ne dit presque rien au générateur.** C'est le défaut des essais 2 et 3 de la passe visage, cette fois dans l'espace des codes.

**Ce que ça change :**
- **E3, tel qu'il est écrit, ne vaut pas le coût.** Un générateur réservé à la tête, conditionné de la même façon, risque de reproduire ce défaut.
- **Avant tout nouvel entraînement, la piste la moins chère est le guidage sans classifieur sur le code.** `code_flow` a été entraîné avec 10 % de code nul (`z_dropout` 0,1). On peut donc, sans réentraîner, échantillonner avec `v = v_nul + w (v_z − v_nul)`, w ∈ {1 ; 2 ; 3}.
  - S'il suffit, la tête suit son code.
  - S'il ne suffit pas, le code lui-même est trop pauvre : c'est un code global de 64 nombres, lu sur 2 048 points. Il faudra alors un code par os, lu localement (§1.2), dans un générateur de tête.
- **Coût du guidage :** une évaluation de validation avec la tête seule et trois valeurs de w. Chaque échantillonnage coûte deux passes du réseau. Je l'estime à 1 h à 1 h 30 de Kaggle (non mesuré). Le code n'est pas encore écrit.

## 8. Préparation du guidage sur le code (2026-12-10, rien n'est encore envoyé)

**Le code :**
- `BoneCodeFlow.sample(..., guidance=w)` calcule `v = v_nul + w (v_z − v_nul)` à chaque pas. Les tests vérifient trois points :
  - w = 1 redonne l'échantillon d'avant ;
  - w = 0 donne l'échantillon sans code ;
  - w = 3 s'éloigne davantage de l'échantillon sans code.
- `eval_code_flow.py --guidance w` applique ce guidage à l'évaluation.

**Contrôle sur CPU** (point de reprise d'E2 à l'époque 100, une créature de test) : quand w passe de 1 à 2, 3 puis 5, l'écart relatif des codes à ceux sans code passe de 0,18 à 0,27, 0,35 puis 0,46. Les valeurs restent finies.

**Noyau Kaggle** : à partir du point de reprise d'E2 (époque 100, sans l'état de l'optimiseur), une évaluation de validation et une mesure des têtes pour chaque w ∈ {2 ; 3 ; 5}.
- La référence w = 1 est E2 lui-même (§7), avec les mêmes graines.
- Le paquet de code fait 138,5 Mo, et la session est plafonnée à 150 min.
- J'estime la durée à 1 h 15 à 1 h 30.

**Critères :**
- tête reconnue dans au moins 75 % des cas, contre 60 % à w = 1 ;
- Chamfer sous 0,045 ;
- épaisseur toujours sous 0,004.

Le guidage ne doit pas faire perdre au corps plus de 10 % sur `lost`.

## 9. Résultats du guidage (2026-12-10, Kaggle, noyau v14)

Le noyau a tourné 64 min sur GPU, pour trois évaluations de validation et trois mesures des têtes. Les graines et les 52 créatures retenues sont les mêmes qu'en E2. La référence w = 1 est E2 (§7).

**Têtes :**

| w | Chamfer | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|
| 1 (E2) | 0,0665 | 46 % | 0,0025 | 60 % |
| 2 | 0,0615 | 46 % | 0,0025 | 60 % |
| 3 | 0,0621 | 45 % | 0,0025 | 58 % |
| 5 | 0,0697 | 53 % | 0,0025 | 58 % |
| `appendage_v1` | 0,0509 | 22 % | 0,0086 | 65 % |

Les têtes réelles ont une épaisseur de 0,0036.

**Corps entier :**

| w | `lost` cumulé | Reconnaissance top 1 |
|---|---|---|
| 1 (E2) | 0,423 | 97 % |
| 2 | 0,418 | 92 % |
| 3 | 0,424 | 93 % |
| 5 | 0,454 | 95 % |

**Face aux critères du §8 :**
- reconnaissance d'au moins 75 % : échoue à toutes les valeurs de w (58 à 60 %) ;
- Chamfer sous 0,045 : échoue (0,061 au mieux, à w = 2) ;
- épaisseur sous 0,004 : tenue ;
- corps pas plus de 10 % moins bon sur `lost` : tenu à w = 2 et 3, limite à w = 5 (+7 %).

**Lecture :**
- Le guidage déplace bien les codes (contrôle sur CPU, §8), mais pas vers la bonne tête. Le Chamfer gagne 8 % à w = 2, et la reconnaissance ne bouge pas.
- À w = 5, tout se dégrade : on pousse dans une direction qui ne porte pas l'identité de la tête.
- Le code global de 64 nombres ne contient donc pas assez d'information sur la tête. Ce n'est pas seulement que le réseau l'ignore.

**Ce que ça change :** la suite logique est un code par os, lu localement autour de la tête (§1.2), dans un générateur qui ne fait que la tête. Cette étape demande d'écrire un nouvel encodeur et un nouvel entraînement. Rien n'est préparé ni envoyé sur Kaggle sans l'accord de l'utilisateur.

## 10. Préparation du générateur de tête à code par os (2026-12-10, rien n'est encore envoyé)

**L'idée.** Le guidage a montré qu'un code global de 64 nombres ne dit pas assez au générateur quelle tête dessiner (§9). Ce générateur lit donc un petit code **par os**, tiré des seuls points de cet os.

**Le modèle** (`models/head_code_flow.py`) :
- Il ne génère que la tête : le sous-arbre de `own_head_top`, plus l'articulation du cou au-dessus, comme racine. Cela fait 5 à 6 articulations en médiane, contre environ 50 pour le corps entier.
- Chaque articulation reçoit un code de 16 nombres. Il est lu par un petit PointNet (43 600 paramètres) sur au plus 64 de ses propres points denses, exprimés dans son repère et à son échelle, comme les lit l'auto-encodeur de champs.
  - 16 nombres par articulation, contre 408 dans sa cible : c'est un goulot, pas une copie.
  - 23 % des articulations de tête n'ont aucun point (les bouts de chaîne). Elles reçoivent un code appris « vide ».
- Le code est ajouté aux jetons de son articulation. Le code global z reste, pour pouvoir partir des poids de `code_flow`.
- Les codes par os sont remplacés ensemble par un code nul dans 10 % des cas. Cela donne le témoin « sans code par os » et permet le guidage sur ce code, sans second entraînement.
- **Départ :** les poids de `code_flow` (époque 300). L'entrée du code par os démarre à zéro : au premier pas, le modèle se comporte exactement comme `code_flow`. Un test le vérifie.
- **Cibles :** celles de l'essai 15, déjà en ligne (`axl-code-targets`). Aucune nouvelle donnée n'est à envoyer.

**L'évaluation** (`scripts/eval_head_flow.py`, puis `scripts/head_code_flow.py`, inchangé) :
- Sur les 60 créatures de validation, tout le squelette est décodé avec ses cibles. Seules les articulations de tête prennent les codes générés ; le cou garde sa cible.
- Trois nuages par créature :

  | Nom | Contenu |
  |---|---|
  | `généré` | Codes par os lus sur les points de la créature |
  | `sans_z` | Codes par os nuls : le modèle s'en sert-il ? |
  | `cible` | Les cibles seules : le plafond |

- La mesure des têtes est celle d'E1, d'E2 et du §9. Les chiffres se comparent donc directement.

**Contrôles sur CPU :**
- La suite complète passe : 500 tests, 2 ignorés. Les nouveaux tests couvrent quatre points :
  - le découpage de la tête ;
  - le repère des points ;
  - le remplacement des seules articulations de tête ;
  - le départ identique à `code_flow`.
- Sur 200 créatures d'entraînement, 180 ont une tête. Un exemple coûte 23 ms.
- La chaîne d'évaluation tourne de bout en bout sur 2 créatures de validation.
- **Un court surapprentissage sur CPU ne tranche pas.** Sur 32 têtes d'entraînement et 337 pas, la perte passe de 0,81 à 0,365, avec ou sans code par os (même bruit des deux côtés). Sur si peu de créatures, le squelette suffit à les reconnaître, et le code par os n'apporte rien. Ce n'est pas un signe que le modèle l'ignorera sur 3 330 créatures, mais ce n'est pas non plus une preuve du contraire.
- L'entraînement affiche donc, toutes les 10 époques, la perte avec et sans code par os sur 60 têtes de test, à bruit égal. Un écart qui se creuse dira que le code est lu, même si les têtes déçoivent.

**Noyau Kaggle prévu** (une session) :
1. L'entraînement : 150 époques au plus, plafonné à 110 min.
2. L'évaluation de validation, puis la mesure des têtes.
3. La même évaluation avec un guidage w = 2 sur le code par os, puis sa mesure.

**Durée estimée :** 2 h 30 au plus, plafond de session à 200 min. E2 tournait à 49 créatures par seconde sur des squelettes entiers ; une tête a environ 9 fois moins d'articulations, mais le chargement des points pourrait limiter la vitesse. Non mesuré sur GPU.

**Ce qu'il faudra envoyer :** une nouvelle version du paquet de code `creature-body-code`. Il contient les poids de `code_flow` sans l'état de l'optimiseur (122 Mo) et ceux des champs de l'essai 15 (27 Mo).

**Critères** (les mêmes qu'au §8) :
- tête reconnue dans au moins 75 % des cas ;
- Chamfer sous 0,045 ;
- épaisseur sous 0,004.

S'y ajoute un critère propre à ce modèle : le témoin sans code par os doit être nettement moins bon. Sinon, le modèle n'a pas appris à lire le code.

## 11. Résultats du générateur de tête à code par os (2026-12-11, Kaggle, noyau v15)

Le noyau a tourné 2 h 37 sur GPU : 1 h d'entraînement (150 époques à 140 créatures/s), puis deux évaluations et deux mesures. Les 52 créatures retenues et les graines sont les mêmes qu'en E2 et au §9. Le point évalué est l'époque 150, la dernière.

**Têtes :**

| Nuage | Chamfer | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|
| `généré` (w = 1) | 0,0618 | 39 % | 0,0024 | **71 %** |
| `généré` (w = 2) | 0,0612 | 39 % | 0,0025 | 71 % |
| `sans_z` (codes par os nuls) | 0,0682 | 45 % | 0,0023 | 60 % |
| `cible` (plafond) | 0,0319 | 8 % | 0,0022 | 90 % |
| E2 (§7) | 0,0665 | 46 % | 0,0025 | 60 % |
| `appendage_v1` | 0,0509 | 22 % | 0,0086 | 65 % |

Les têtes réelles ont une épaisseur de 0,0036.

**Face aux critères du §10 :**
- reconnaissance d'au moins 75 % : manquée de peu (71 %) ;
- Chamfer sous 0,045 : échoue (0,061) ;
- épaisseur sous 0,004 : tenue ;
- témoin sans code par os nettement moins bon : tenu (60 % contre 71 %, Chamfer +10 %, perdu 45 % contre 39 %).

**La sonde de perte (60 têtes de test, bruit égal) :**

| Époque | 1 | 10 | 30 | 50 | 100 | 150 |
|---|---|---|---|---|---|---|
| Avec codes par os | 0,715 | **0,688** | 0,706 | 0,753 | 0,816 | 0,826 |
| Codes nuls | 0,715 | 0,695 | 0,718 | 0,767 | 0,833 | 0,844 |
| Perte d'entraînement | 0,664 | 0,593 | 0,552 | 0,490 | 0,402 | 0,377 |

**Lecture :**
- **Le code par os est lu.** C'est la première fois qu'un conditionnement fait bouger la reconnaissance : +11 points sur le témoin, alors que le guidage sur z ne la faisait pas bouger du tout (§9). L'écart de sonde s'ouvre dès l'époque 10 et reste stable, autour de 0,017.
- **Le modèle surapprend fortement.** La perte de test est au plus bas à l'époque 10, puis remonte de 20 % pendant que la perte d'entraînement baisse de 36 %. Le point évalué (époque 150) est donc le plus surappris. Seules les époques 50, 100 et 150 ont été gardées ; l'époque 10 n'existe plus.
- **Le guidage à w = 2 n'apporte presque rien** (Chamfer −1 %, reconnaissance égale).
- **L'écart au plafond reste grand.** Les cibles donnent 90 % de reconnaissance et un Chamfer de 0,032 ; le générateur n'en prend qu'une partie. Ce n'est donc pas l'auto-encodeur de champs qui bloque, c'est la génération des codes.
- L'épaisseur reste sous celle des têtes réelles pour tous les nuages, cibles comprises : elle ne départage rien ici.

**Ce que ça suggère (avis du rédacteur, non testé) :**
1. **Arrêter tôt et régulariser**, sans changer le modèle : garder un point toutes les 5 époques, choisir celui où la sonde est la plus basse, et ajouter du dropout ou de l'augmentation (rotations, échelle). Coût : environ 1 h de GPU. C'est le test le moins cher pour savoir si les 71 % montent quand on enlève le surapprentissage.
2. **Un code par os plus riche** (32 nombres, plus de points), si l'étape 1 plafonne sous 75 %.
3. Le guidage n'est pas à poursuivre sur ce modèle.

Rien n'est relancé sur Kaggle sans l'accord de l'utilisateur.

## 12. Préparation du générateur de tête régularisé (2026-12-11, rien n'est encore envoyé)

**Pourquoi.** Au §11, la perte sur les têtes de test était au plus bas à l'époque 10, puis remontait de 20 %. Or c'est l'époque 150, la plus surapprise, qui a été évaluée. Cet essai garde le même modèle et la même mesure. Il ne change que la manière d'entraîner, pour savoir si les 71 % de reconnaissance montent quand on enlève le surapprentissage.

**Ce qui change** (`configs/head_flow_reg.yaml`) :

| | §10–§11 | Ici |
|---|---|---|
| Époques | 150 | 40 (taux d'apprentissage en cosinus sur 40) |
| Dropout dans le débruiteur | aucun | 0,1 (attention et sortie du bloc) |
| Décroissance des poids | 0,00001 | 0,01 |
| Points des codes par os | 64 tirés au hasard | idem, plus un bruit de 0,05 (à l'échelle de l'os) et seulement 50 à 100 % des points gardés |
| Sonde de perte | toutes les 10 époques | toutes les 2 époques |
| Point évalué | le dernier | `best.pt` : celui où la sonde est la plus basse |

- Les augmentations ne touchent que l'entrée du code par os, jamais les cibles. Une déformation du squelette aurait changé les codes à prédire.
- Le dropout est placé sans renommer aucun poids : les poids de `code_flow` se chargent toujours tels quels. Un test le vérifie.
- La sonde porte sur 60 têtes du jeu de test, et l'évaluation sur les 60 créatures de validation. Choisir l'époque sur la sonde ne biaise donc pas la mesure.

**Contrôles sur CPU :**
- La suite complète passe (503 tests, 2 ignorés). Elle compte 3 nouveaux tests :
  - le dropout n'empêche pas le chargement des anciens poids, et ne change rien en mode évaluation ;
  - l'augmentation garde le remplissage et une part des propres points de l'os ;
  - l'entraînement garde `best.pt` sans l'état de l'optimiseur.
- Sur de vraies créatures d'entraînement : les poids de `code_flow` se chargent sans clé manquante ni en trop, un exemple augmenté coûte 6 ms, et la perte est finie.

**Noyau Kaggle prévu** (une session, plafond 120 min) :
1. L'entraînement : 40 époques, plafonné à 40 min. Il devrait durer environ 17 min à la vitesse du §11.
2. L'évaluation de validation avec `best.pt`, sans les cibles. Le plafond est connu (§11), et cela économise un tiers du décodage.
3. La mesure des têtes.

Pas de guidage : il n'apportait rien au §11.

**Durée estimée :** environ 1 h. Le décodage des champs domine : 38 min pour l'évaluation sans cibles au §11.

**Ce qu'il faudra envoyer :** une nouvelle version du paquet de code `creature-body-code`, avec les mêmes poids qu'au §10 (`code_flow` époque 300, champs de l'essai 15). Aucune nouvelle donnée.

**Critères :**
- reconnaissance d'au moins 75 % ;
- Chamfer sous 0,045 ;
- témoin sans code par os nettement moins bon.

Si la reconnaissance reste vers 71 %, le surapprentissage n'était pas ce qui limitait. On passera alors à un code par os plus riche (§11, point 2).

## 13. Résultats du générateur de tête régularisé (2026-12-11, Kaggle, noyau v16)

Le noyau a tourné 59 min sur GPU : 21 min d'entraînement (40 époques à 145 créatures/s), 37 min d'évaluation, puis la mesure. Les 52 créatures retenues et les graines sont les mêmes qu'aux §7, §9 et §11.

**La sonde (60 têtes de test) :**

| Époque | 1 | 2 | **4** | 6 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|---|
| Avec codes par os | 0,711 | 0,708 | **0,699** | 0,701 | 0,729 | 0,773 | 0,795 |
| Codes nuls | 0,712 | 0,708 | 0,704 | 0,705 | 0,732 | 0,776 | 0,797 |
| Perte d'entraînement | 0,758 | | | | 0,566 | 0,452 | 0,380 |

`best.pt` est l'époque 4. La régularisation n'a pas freiné le surapprentissage : la perte de test remonte dès l'époque 6, comme au §11. L'écart entre les deux lignes reste minuscule, 0,005 au plus contre 0,017 au §11.

**Têtes (époque 4) :**

| Nuage | Chamfer | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|
| `généré` | 0,0592 | 36 % | 0,0026 | 65 % |
| `sans_z` (codes par os nuls) | 0,0562 | 36 % | 0,0026 | 69 % |
| §11, `généré` (époque 150) | 0,0618 | 39 % | 0,0024 | 71 % |
| §11, `sans_z` | 0,0682 | 45 % | 0,0023 | 60 % |
| `appendage_v1` | 0,0509 | 22 % | 0,0086 | 65 % |

**Face aux critères du §12 :**
- reconnaissance d'au moins 75 % : échoue (65 %) ;
- Chamfer sous 0,045 : échoue (0,059) ;
- témoin sans code par os nettement moins bon : **échoue**, il est même un peu meilleur.

**Lecture :**
- Arrêter tôt rend les têtes un peu moins floues en moyenne : Chamfer de 0,059 contre 0,062, perdu de 36 % contre 39 %. Mais elles ne sont plus propres à leur créature.
- À l'époque 4, le modèle ne lit presque pas le code par os : le témoin fait aussi bien. Le modèle n'apprend à s'en servir qu'en s'entraînant longtemps, et c'est justement là qu'il surapprend. Les 71 % du §11 avaient ce prix.
- **Le critère d'arrêt était mal choisi.** La perte de test mesure surtout le débruitage d'ensemble, pas l'identité de la tête. La minimiser choisit un point où le code par os ne sert pas encore.
- Sur 52 créatures, un point de reconnaissance vaut environ 2 %. L'écart de 65 à 69 % tient donc à 2 créatures : c'est du bruit. L'écart de 60 à 71 % au §11 en représente 6.

**Ce que ça suggère (avis du rédacteur, non testé) :**
1. **N'entraîner que la voie du code par os.** On gèle le débruiteur de `code_flow` et on n'apprend que l'encodeur local et `local_in`, soit environ 50 000 paramètres au lieu de 30 M. Le débruiteur ne peut plus surapprendre, et toute amélioration doit passer par le code. On suit l'écart de la sonde plutôt que la perte. Coût : environ 1 h de GPU.
2. **Évaluer les époques 50 et 100 du §11**, dont les poids sont déjà rapatriés. On verrait si les 71 % s'obtiennent avec moins de surapprentissage. Coût : environ 40 min de GPU par époque, aucun entraînement.
3. Si ni l'un ni l'autre ne dépasse 71 %, passer à un code par os plus riche (§11, point 2).

Rien n'est relancé sur Kaggle sans l'accord de l'utilisateur.

## 14. Préparation du générateur de tête à débruiteur gelé (2026-12-11, rien n'est encore envoyé)

**Pourquoi.** Aux §11 et §13, le modèle n'apprenait à lire le code par os qu'en surapprenant tout entier. Ici, le débruiteur de `code_flow` (époque 300) est gelé. Seule la voie du code par os apprend :
- l'encodeur local ;
- `local_in` ;
- le code nul.

Cela fait 50 096 paramètres sur 30,6 M. Le débruiteur ne peut plus surapprendre, et tout gain doit passer par le code.

**Ce qui change** (`configs/head_flow_frozen.yaml`, par rapport au §12) :

| | §12 | Ici |
|---|---|---|
| Paramètres entraînés | tous (30,6 M) | la voie du code par os (50 k) |
| Dropout dans le débruiteur | 0,1 | aucun (il ne s'entraîne plus) |
| Taux d'apprentissage | 0,0001 | 0,001 (petit module parti de zéro) |
| Décroissance des poids | 0,01 | 0,0001 |

Le reste ne change pas :
- 40 époques ;
- bruit et tirage partiel des points par os ;
- sonde toutes les 2 époques ;
- évaluation de `best.pt`.

**Ce que dit le témoin.** Le témoin sans code par os vaut ici presque exactement `code_flow` sur la tête : seul le code nul appris diffère. Au départ, le modèle est donc E2 (60 % de reconnaissance, §7). L'écart entre `généré` et `sans_z` mesure alors directement ce que le code apporte.

**Contrôles sur CPU :**
- La suite complète passe (504 tests, 2 ignorés). Un nouveau test vérifie deux points : après l'entraînement, tous les poids de `code_flow` sont identiques, et `local_in` a quitté zéro.
- Sur de vraies créatures, les poids se chargent sans clé manquante ni en trop, et 50 096 paramètres sont entraînables.

**Noyau Kaggle prévu :** le même qu'au §12 (une session, plafond de 120 min) :
1. l'entraînement, plafonné à 40 min ;
2. l'évaluation de validation avec `best.pt`, sans les cibles ;
3. la mesure des têtes.

**Durée estimée :** environ 1 h, comme le noyau v16. La rétropropagation traverse toujours le débruiteur pour atteindre `local_in`.

**Ce qu'il faudra envoyer :** une nouvelle version du paquet de code `creature-body-code` (environ 138,5 Mo), avec les mêmes poids qu'aux §10 et §12. Aucune nouvelle donnée.

**Critères :**
- reconnaissance d'au moins 75 % ;
- Chamfer sous 0,045 ;
- témoin sans code par os nettement moins bon.

Si l'écart avec le témoin reste faible, le code de 16 nombres porte trop peu d'information sur la tête. On passera alors à un code plus riche (§11, point 2).

## 15. Résultats du générateur de tête à débruiteur gelé (2026-12-11, Kaggle, noyau v17)

Le noyau a tourné 54 min sur GPU : 11 min d'entraînement (40 époques à 220 créatures/s), 34 min d'évaluation, puis la mesure. Les 52 créatures et les graines sont les mêmes qu'aux sections précédentes. `best.pt` est l'époque 30.

**La sonde (60 têtes de test) :**

| Époque | 1 | 10 | 20 | **30** | 40 |
|---|---|---|---|---|---|
| Avec codes par os | 0,873 | 0,844 | 0,828 | **0,825** | 0,825 |
| Codes nuls | 0,946 | 0,888 | 0,883 | 0,883 | 0,883 |
| Écart | 0,073 | 0,045 | 0,055 | 0,058 | 0,058 |

- **Aucun surapprentissage :** la perte de test baisse puis se stabilise.
- **L'écart est trois fois plus grand qu'au §11** (0,058 contre 0,017), et dix fois plus qu'au §13.
- **Mais toute la courbe est plus haute** : 0,83 contre 0,69 à 0,70 aux §11 et §13. Le débruiteur de `code_flow` a été entraîné sur des squelettes entiers. Gelé, il ne s'adapte jamais aux squelettes réduits à la tête : sa perte y était de 0,93 au départ (§10). Dans les §11 et §13, l'entraînement complet corrigeait cela dès la première époque.

**Têtes (époque 30) :**

| Nuage | Chamfer | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|
| `généré` | 0,0628 | 39 % | 0,0026 | 69 % |
| `sans_z` (codes par os nuls) | 0,0780 | 55 % | 0,0029 | 56 % |
| §11, `généré` (époque 150) | 0,0618 | 39 % | 0,0024 | 71 % |
| §13, `généré` (époque 4) | 0,0592 | 36 % | 0,0026 | 65 % |
| `appendage_v1` | 0,0509 | 22 % | 0,0086 | 65 % |

**Face aux critères du §14 :**
- reconnaissance d'au moins 75 % : échoue (69 %) ;
- Chamfer sous 0,045 : échoue (0,063) ;
- témoin sans code par os nettement moins bon : **tenu, et plus nettement que jamais**. Il gagne 13 points de reconnaissance (7 créatures sur 52), et le Chamfer baisse de 20 %.

**Lecture :**
- **Le code par os porte bien l'identité de la tête.** Il l'apporte sans aucun surapprentissage, à 50 000 paramètres. Le doute du §13 est levé : le code de 16 nombres n'est pas trop pauvre pour être utile.
- **Ce qui manque maintenant, c'est un débruiteur adapté aux têtes seules.** Le témoin fait 56 %, moins bien qu'E2 (60 %), qui générait le squelette entier. On part donc d'une base plus faible, et le code rattrape à peine le §11.
- Les deux leviers sont donc séparables :
  - adapter le débruiteur aux têtes : c'est ce que faisaient les premières époques des §11 et §13 ;
  - apprendre à lire le code : c'est ce que fait ce run, sans surapprendre.

**Ce que ça suggère (avis du rédacteur, non testé) :**
1. **Les deux étapes à la suite.** On part de `best.pt` du §13 (époque 4) : il est déjà adapté aux têtes, pas encore surappris, et sa sonde vaut 0,699. On le gèle, puis on entraîne seulement la voie du code par os, comme ici. Si les deux gains s'additionnent, la sonde devrait descendre nettement sous 0,69, et la reconnaissance dépasser 71 %. Les poids sont déjà rapatriés (`build/kaggle_e5/out/out/head_flow_reg/best.pt`, 122 Mo) et le code est prêt (`train_only`). Il suffit d'une config et d'envoyer ces poids. Coût : environ 1 h de GPU.
2. Ensuite seulement, un code plus riche (32 nombres), si l'étape 1 plafonne sous 75 %.

Rien n'est relancé sur Kaggle sans l'accord de l'utilisateur.

## 16. Préparation du générateur de tête en deux étapes (2026-12-11, rien n'est encore envoyé)

**L'idée** (§15, point 1) : enchaîner les deux leviers séparés aux §13 et §15.
1. **Adapter le débruiteur aux têtes seules.** C'est déjà fait : `best.pt` du §13 (époque 4) a une sonde de 0,699 et n'a pas encore surappris.
2. **Apprendre à lire le code par os**, débruiteur gelé, comme au §15. Seule la voie du code apprend : 50 096 paramètres.

**Ce qui change** (`configs/head_flow_two_steps.yaml`) : un seul réglage diffère du §14, le point de départ. C'est `best.pt` du §13 au lieu de `code_flow` (époque 300). Le reste est identique au §14 :
- taux d'apprentissage de 0,001 ;
- 40 époques ;
- bruit et tirage partiel des points par os ;
- sonde toutes les 2 époques ;
- évaluation de `best.pt`.

**Contrôles sur CPU :**
- Les poids du §13 se chargent dans cette config avec toutes leurs clés (chargement strict).
- Sur les 60 têtes de la sonde, avec 2 graines, la perte vaut 0,688 avec les codes et 0,694 sans. On retrouve bien le départ attendu, vers 0,69 contre 0,87 au début du §15.
- Le code n'a pas changé depuis le §14 : la suite de 504 tests passe déjà.

**Noyau Kaggle prévu :** le même qu'aux §12 et §14 (une session, plafond de 120 min) :
1. l'entraînement, plafonné à 40 min ;
2. l'évaluation de validation avec `best.pt`, sans les cibles ;
3. la mesure des têtes.

**Durée estimée :** environ 1 h, comme le noyau v17.

**Ce qu'il faudra envoyer :** une nouvelle version du paquet de code `creature-body-code`. Les poids de `code_flow` n'y sont plus, car ils ne servent plus. Ils sont remplacés par ceux du §13 (`head_flow_reg/best.pt`, 122 Mo, sans l'état de l'optimiseur). Les champs de l'essai 15 (27 Mo) restent. Aucune nouvelle donnée.

**Critères :**
- reconnaissance d'au moins 75 % ;
- Chamfer sous 0,045 ;
- témoin sans code par os nettement moins bon.

Le témoin vaut ici le §13 sans code (69 %). Si les deux gains s'additionnent, la sonde doit descendre nettement sous 0,69.

## 17. Résultats du générateur de tête en deux étapes (2026-12-11, Kaggle, noyau v18)

Le noyau a tourné 52 min sur GPU : 11 min d'entraînement, 37 min d'évaluation, puis la mesure. `best.pt` est l'époque 38. Les 52 créatures et les graines n'ont pas changé.

**La sonde (60 têtes de test) :**

| Époque | 1 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Avec codes par os | 0,693 | 0,687 | 0,682 | 0,680 | 0,680 |
| Codes nuls | 0,700 | 0,698 | 0,698 | 0,698 | 0,698 |
| Écart | 0,007 | 0,011 | 0,016 | 0,018 | 0,018 |

La sonde descend sous 0,69, mais de peu : 0,680. L'écart plafonne à 0,018, au niveau du §11 (0,017), loin du §15 (0,058).

**Têtes :**

| Nuage | Chamfer | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|
| `généré` | 0,0567 | 36 % | 0,0024 | 67 % |
| `sans_z` (codes par os nuls) | 0,0587 | 36 % | 0,0023 | 67 % |
| `appendage_v1` | 0,0509 | 22 % | 0,0086 | 65 % |

**Face aux critères du §16 :**
- reconnaissance d'au moins 75 % : échoue (67 %) ;
- Chamfer sous 0,045 : échoue (0,057, le meilleur des générateurs de tête mais encore loin) ;
- témoin sans code par os nettement moins bon : échoue. La reconnaissance est égale, et le Chamfer ne gagne que 3 %.

**Lecture : les deux gains ne s'additionnent pas.**
- Au §15, les 13 points apportés par le code compensaient surtout un débruiteur pas adapté aux têtes. Une fois le débruiteur adapté, le code n'ajoute presque plus rien. Ce que le code de 16 nombres apprend à transmettre, le débruiteur adapté le devine déjà à partir du squelette de la tête et du code global.
- **Tous les essais finissent dans la même bande.** E2, le guidage et les §11 à §17 donnent 60 à 71 % de reconnaissance et un Chamfer de 0,057 à 0,068. Les cibles décodées par les mêmes champs, elles, atteignent 90 % et 0,032 (§11). Changer le conditionnement ou l'entraînement déplace les résultats à l'intérieur de cette bande sans en sortir.

**Ce que ça suggère (avis du rédacteur, non testé) :**
1. **Diagnostiquer avant d'ajouter de la capacité.** On évalue le modèle surappris du §11 (époque 150, déjà rapatrié) sur des créatures d'**entraînement**, avec la même mesure. Deux issues possibles :
   - Si ses têtes d'entraînement approchent les cibles (environ 90 %), le générateur sait dessiner des têtes nettes. La limite est alors l'information disponible à la génération, et la suite est un code plus riche.
   - Si elles restent dans la bande (environ 70 %), même en ayant mémorisé ces créatures, la limite est dans l'échantillonnage du flot lui-même (nombre de pas, moyennage des modes) ou dans la normalisation des codes. Ajouter du conditionnement n'y changera rien.

   Cela demande un petit ajout à `eval_head_flow.py` (choisir le jeu d'entraînement). Coût : environ 40 min de GPU, sans entraînement.
2. Selon l'issue : un code par os plus riche, ou un travail sur l'échantillonnage (plus de pas, autre solveur).

Rien n'est relancé sur Kaggle sans l'accord de l'utilisateur.

## 18. Préparation du diagnostic sur les créatures d'entraînement (2026-12-11, rien n'est encore envoyé)

**La question** (§17, point 1) : le générateur sait-il seulement dessiner des têtes nettes ? Tous les essais plafonnent entre 60 et 71 % de reconnaissance, alors que les cibles atteignent 90 %. On mesure donc les têtes du modèle le plus surappris, celui du §11 à l'époque 150, sur des créatures qu'il a vues à l'entraînement.
- **S'il approche les cibles,** il sait dessiner des têtes nettes. Ce qui manque est alors l'information disponible à la génération.
- **S'il reste vers 70 % sur des créatures qu'il a mémorisées,** la limite est dans l'échantillonnage du flot ou dans la normalisation des codes.

**Ce qui est ajouté :**
- `scripts/head_reference.py` tire au hasard (graine 0) 60 créatures d'entraînement qui ont une tête et des cibles. Pour chacune, il garde le nuage réel dense de 8 192 points, tiré comme pour les références de validation (squelette à appendices, suréchantillonnage 4). Le script tourne dans le noyau, sur les données déjà en ligne : aucune donnée n'est à envoyer.
- `eval_head_flow.py` et `head_code_flow.py` reçoivent une option `--split` (`test` par défaut, donc inchangé), et le premier une option `--reference`. Sans nuage d'`appendage_v1` dans la référence, la mesure omet simplement cette source.

**Contrôles sur CPU :**
- La suite complète passe (505 tests, 2 ignorés). Un nouveau test couvre `head_reference.py`.
- La chaîne entière tourne sur 3 créatures d'entraînement, à résolution réduite : référence, puis évaluation avec les cibles, puis mesure.

**Noyau Kaggle prévu** (une session, plafond de 120 min) :
1. La référence des 60 créatures d'entraînement.
2. L'évaluation du §11, époque 150, **avec** les cibles, car le plafond sur ces créatures n'est pas connu. Trois nuages par créature : généré, sans code par os, cible.
3. La mesure des têtes.

**Durée estimée :** environ 1 h, comme la première évaluation du §11 avec cibles (54 min).

**Ce qu'il faudra envoyer :** une nouvelle version du paquet de code `creature-body-code`. Il contient les poids du §11 à l'époque 150 sans l'état de l'optimiseur (123 Mo) et les champs de l'essai 15 (27 Mo).

**Lecture prévue :**

| Têtes d'entraînement, `généré` | Conclusion |
|---|---|
| Proche de `cible` (≥ 85 %, Chamfer vers 0,035) | Le générateur sait dessiner ; il faut plus d'information (code par os plus riche) |
| Vers 70 %, Chamfer vers 0,06 | La limite est dans l'échantillonnage ou la normalisation ; plus de conditionnement n'y fera rien |

## 19. Résultats du diagnostic sur les créatures d'entraînement (2026-12-12, Kaggle, noyau v19)

Le modèle du §11 à l'époque 150 est mesuré sur 60 créatures d'entraînement tirées au hasard (graine 0). Une seule est écartée par la mesure ; il en reste 59. Les trois étapes se terminent sans erreur, en 59 min de GPU environ.

**Têtes :**

| Nuage | Chamfer | Hors > 0,02 | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|---|
| `généré` | 0,0547 | 57 % | 36 % | 0,0027 | 63 % |
| `cible` | 0,0353 | 20 % | 11 % | 0,0025 | 93 % |
| `sans_z` (codes par os nuls) | 0,0633 | 66 % | 41 % | 0,0027 | 54 % |

Les vraies têtes ont une épaisseur de 0,0045.

**Pour rappel, les créatures de validation (§11, même modèle) :** généré 0,0618 / 39 % / 71 %, cible 0,0319 / 8 % / 90 %. La reconnaissance se calcule parmi les têtes du même jeu (59 ici, 52 là-bas) : les deux chiffres ne se comparent qu'à peu près. En revanche, **l'écart à la cible est le même : environ 30 points de reconnaissance et un Chamfer 1,5 fois plus grand.**

**Créature par créature :**
- le Chamfer du généré vaut en médiane 1,48 fois celui de la cible (quartiles 1,32 et 1,82) ;
- seulement 9 créatures sur 59 restent à moins de 1,2 fois la cible ;
- le généré bat `sans_z` sur 42 créatures sur 59 : le code par os sert, mais ne suffit pas.

**Sur la planche :** les silhouettes générées sont justes (crâne, cou, oreilles, trompe), mais les détails fins disparaissent. Les oreilles pointues de l'animal 506568ac deviennent des bosses rondes, et le creux de l'œil de l'animal 60f23ac9 se remplit. Les cibles, décodées par les mêmes champs, gardent ces détails.

**Face à la lecture prévue au §18 :** c'est le deuxième cas. Le générateur a vu ces créatures 150 fois et sa perte d'entraînement y est basse, mais ses têtes restent dans la bande des 60 à 71 %. **Ce n'est pas l'information qui manque à la génération.**

**Ce que ça suggère (avis du rédacteur, non testé) :** l'écart naît entre la perte du flot, qui est petite, et la tête décodée, qui est floue. Deux causes possibles, chacune testable sans entraînement :
1. **Le décodeur amplifie de petites erreurs de code.** Les champs sont peut-être très sensibles à certaines directions du code, que la perte du flot (une erreur moyenne sur des codes normalisés) ne pèse pas. Test : ajouter aux codes cibles un bruit de l'ampleur de l'erreur du flot, décoder, mesurer. Si les têtes bruitées tombent vers 65 %, la cause est là, et la suite est une perte qui pèse les codes comme le décodeur (par exemple une perte sur l'occupation décodée), ou une normalisation par os.
2. **L'échantillonnage moyenne les détails.** Le flot pourrait produire un code « moyen » entre plusieurs têtes plausibles. Test : refaire la génération avec plus de pas, ou mesurer l'erreur entre code généré et code cible directement.

Le premier test peut tourner sur CPU, sur une dizaine de créatures et à résolution réduite, comme le contrôle du §18. Il ne demande aucun envoi sur Kaggle.

## 20. Sensibilité du décodeur aux erreurs de code (2026-12-12, sur CPU, sans Kaggle)

**La question** (§19, point 1) : les champs décodent-ils mal de petites erreurs de code, ou l'erreur du générateur est-elle grosse ?

**Le test.** Nouveau script `scripts/head_code_noise.py`. On prend les 20 premières créatures d'entraînement de la référence du §19 et le modèle du §11 à l'époque 150. Pour chaque créature, on remplace les codes des os de la tête de plusieurs façons, on décode à la résolution 128, puis on mesure avec `head_code_flow.py`, qui reçoit une option `--sources`. Les variantes :
- `cible` et `généré`, comme au §19 ;
- `bruit_0.5` et `bruit_1` : la cible plus un bruit gaussien de 0,5 ou 1 fois l'écart quadratique de l'erreur du générateur, dimension par dimension, mesuré sur ces mêmes têtes ;
- `gen_codes`, `gen_positions`, `gen_latents` : la cible avec une seule des trois parties prise dans la tête générée. Chaque os porte un code de 128 nombres, et 8 ancres, chacune avec une position et un latent de 32 nombres ;
- `pas_200` : la tête générée avec 200 pas d'Euler au lieu de 50.

Environ 50 min de CPU. La suite complète passe (506 tests, 2 ignorés, avec un nouveau test des fonctions du script).

**Taille de l'erreur du générateur**, dans l'espace normalisé du flot, où chaque dimension des données a un écart type de 1 :

| Partie | Écart quadratique de l'erreur |
|---|---|
| Codes (128 par os) | 0,74 |
| Positions des ancres | 1,09 |
| Latents des ancres (8 × 32 par os) | 1,01 |

Prédire la moyenne du jeu de données donnerait une erreur de 1 par construction. **Sur les ancres, le générateur ne fait pas mieux que la moyenne, même sur des créatures apprises.**

**Têtes** (20 créatures ; la reconnaissance se lit donc par pas de 5 points) :

| Source | Chamfer | Perdu > 0,03 | Tête reconnue |
|---|---|---|---|
| `cible` | 0,0332 | 13 % | 95 % |
| `généré` | 0,0675 | 40 % | 75 % |
| `bruit_0.5` | 0,0408 | 16 % | 95 % |
| `bruit_1` | 0,0488 | 31 % | 90 % |
| `gen_codes` | 0,0398 | 18 % | 95 % |
| `gen_positions` | 0,0388 | 14 % | 95 % |
| `gen_latents` | 0,0517 | 35 % | 75 % |
| `pas_200` | 0,0686 | 40 % | 75 % |

**Lecture :**
1. **Le décodeur n'est pas le coupable.** Un bruit au hasard de la même taille que l'erreur du générateur ne coûte que 5 points de reconnaissance (90 %), avec un Chamfer de 0,049 au lieu de 0,068. L'erreur réelle fait bien plus de dégâts qu'un bruit de même taille : elle va dans une direction cohérente, celle d'une tête « moyenne » aux détails effacés.
2. **Les latents des ancres portent presque toute la perte.** Remplacer seulement les codes ou seulement les positions garde 95 % de reconnaissance. Remplacer seulement les latents fait tomber à 75 %, autant que la tête générée entière.
3. **Plus de pas n'aide pas.** 200 pas donnent le même résultat que 50. L'erreur ne vient pas de l'intégration.

**Ce que ça change au §19.** Le §19 concluait que l'information ne manquait pas, parce que le modèle avait appris ces créatures. Or le générateur ne reproduit pas leurs latents : il tire des latents plausibles, mais pas ceux de la créature. Deux explications restent possibles, et ce test ne les sépare pas :
- la loi des latents, sachant le conditionnement, reste large, et chaque tirage en prend un au hasard ;
- le flot apprend une moyenne des latents qui efface les détails.

**Ce que ça suggère (avis du rédacteur, non testé) :**
1. **Mesurer l'écart entre tirages, sur CPU, en quelques minutes, sans décoder.** On tire plusieurs graines par créature :
   - si les tirages diffèrent entre eux d'environ 1,4 (deux tirages indépendants de la loi des données), le conditionnement ne fixe pas les latents ;
   - s'ils se ressemblent mais restent loin de la cible, le flot converge vers une moyenne.
2. Selon l'issue, viser les latents seulement :
   - donner aux latents des points du voisinage de chaque ancre, au lieu de 64 points par os ;
   - ou les prédire de façon déterministe à partir des points de l'os, comme le fait l'encodeur des champs, en laissant au flot les codes et les positions.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 21. Écart entre tirages (2026-12-12, sur CPU, sans Kaggle)

**La question** (§20, point 1) : le conditionnement fixe-t-il les codes de la tête, ou chaque tirage en prend-il d'autres au hasard ?

**Le test.** Nouveau script `scripts/head_seed_spread.py`, avec un test. Même modèle et mêmes 20 créatures d'entraînement qu'au §20. On tire 8 fois la tête de chaque créature, une graine par tirage. Tout se mesure dans l'espace normalisé du flot, sans décodage : environ 6 min de CPU.

| Partie | Erreur d'un tirage | Écart entre deux tirages | Erreur de la moyenne des 8 tirages | Dispersion des cibles |
|---|---|---|---|---|
| Codes | 0,76 | 0,75 | 0,57 | 1,12 |
| Positions des ancres | 1,11 | 1,12 | 0,82 | 1,18 |
| Latents des ancres | 1,02 | 1,01 | 0,77 | 1,18 |

La dispersion des cibles est leur distance à la moyenne des données ; c'est l'erreur qu'on aurait en prédisant cette moyenne.

**Comment lire.** On décompose chaque tirage en un centre propre à la créature, plus un écart propre au tirage. Si le centre est à une distance b de la cible et que les tirages s'en écartent de σ :
- l'erreur d'un tirage vaut √(b² + σ²) ;
- l'écart entre deux tirages vaut σ√2 ;
- l'erreur de la moyenne de 8 tirages vaut √(b² + σ²/8).

Les trois colonnes mesurées collent à ce modèle. Pour les latents, on trouve **σ ≈ 0,71 et b ≈ 0,73**, et l'erreur de la moyenne prédite vaut 0,77, comme mesurée. Les codes donnent σ ≈ 0,53 et b ≈ 0,54, les positions σ ≈ 0,79 et b ≈ 0,77.

**Lecture : les deux explications du §20 jouent, à parts égales.**
- **Le conditionnement ne fixe pas les latents.** D'un tirage à l'autre, ils bougent d'environ 0,7 écart type, alors même que le modèle a vu ces créatures 150 fois.
- **Le centre des tirages est lui-même loin de la cible**, d'environ 0,7 aussi. Même la moyenne de 8 tirages n'explique qu'environ 57 % de la variance des latents.
- Les codes (128 nombres par os) s'en sortent un peu mieux ; les ancres (positions et latents) sont les plus mal tenues.

Le code global et le code par os de 16 nombres, tiré de 64 points, ne portent donc pas de quoi fixer 8 × 32 latents par os. Le flot les comble par des tirages plausibles. Cela rejoint le §20 : c'est surtout l'erreur des latents qui efface les détails.

**Ce que ça suggère (avis du rédacteur, non testé) :**
1. **Mesurer le plafond d'une prédiction déterministe, sur CPU, sans entraînement.** Dans ce montage, le générateur de tête dispose des points de la tête de la créature. On fait passer ces points dans l'encodeur des champs de l'essai 15, sans l'optimisation qui produit les cibles, puis on décode les latents de tête obtenus, avec les mêmes sources et la même mesure qu'au §20.
   - **Si cette tête approche la cible**, on prédit les latents de façon déterministe à partir des points, et on laisse au flot les codes et les positions, ou rien du tout.
   - **Sinon**, l'optimisation des cibles porte l'essentiel du détail, et il faudra un conditionnement bien plus riche (points autour de chaque ancre).
2. Décoder la moyenne de plusieurs tirages n'est pas proposé : elle réduit l'erreur (0,77 au lieu de 1,02), mais vers une tête moyenne, donc floue.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 22. Plafond de l'encodeur des champs sur la tête (2026-12-12, sur CPU, sans Kaggle)

*Correctif aux §20 et §21 : le code de chaque os compte 128 nombres, pas 16. Les 16 nombres sont ceux du code par os que le générateur lit dans les points (§10). Les deux sections sont corrigées ; leurs conclusions ne changent pas.*

**La question** (§21, point 1) : sans l'optimisation qui fabrique les cibles, l'encodeur des champs de l'essai 15 suffit-il à rendre une tête nette à partir des points de la créature ?

**Le test.** Nouveau script `scripts/head_encoder_ceiling.py`, avec un test. Les cibles sont les codes de l'encodeur, raffinés ensuite par 50 pas d'Adam sur l'occupation de la créature (`refine_codes`). Le script refait le passage dans l'encodeur avec la même graine que les cibles, de sorte que les ancres tombent aux mêmes endroits : elles ne bougent que de 0,004 au plus, l'arrondi en float16 des cibles. On ne raffine pas. On décode ensuite, à la résolution 128, sur les 20 mêmes créatures d'entraînement qu'aux §20-§21, quatre sources :
- `cible` ;
- `encodeur` : les codes de l'encodeur sur tous les os ;
- `tête_encodeur` : la cible, avec les os de la tête (ceux que remplace le générateur) pris dans l'encodeur ;
- `lat_encodeur` : la cible, avec seulement les latents des ancres de la tête pris dans l'encodeur.

Environ 25 min de CPU.

**Têtes :**

| Source | Chamfer | Hors > 0,02 | Perdu > 0,03 | Tête reconnue |
|---|---|---|---|---|
| `cible` | 0,0332 | 19 % | 13 % | 95 % |
| `encodeur` | 0,0358 | 25 % | 14 % | 95 % |
| `tête_encodeur` | 0,0353 | 23 % | 13 % | 95 % |
| `lat_encodeur` | 0,0347 | 22 % | 12 % | 95 % |
| *Rappel §20 : `généré`* | *0,0675* | *56 %* | *40 %* | *75 %* |

La cible donne exactement les chiffres du §20 : les deux mesures se comparent donc directement.

L'écart entre les latents de l'encodeur et ceux des cibles, sur la tête, vaut 0,11 en moyenne. Rapporté à l'écart type des latents dans le flot (0,81), cela fait environ 0,14, contre 1,01 pour le générateur.

**Lecture : l'encodeur seul atteint presque la cible.**
- L'optimisation des cibles n'apporte qu'un Chamfer de 0,0358 → 0,0332, et aucune reconnaissance en plus. **L'essentiel du détail de la tête est déjà dans la sortie directe de l'encodeur.**
- Le générateur, lui, en perd la moitié (0,0675, 75 %), alors qu'il dispose des mêmes points.
- Les §20 à §22 se recoupent : le flot tire des latents plausibles au lieu de ceux que les points de la créature donnent directement.

**Ce que ça suggère (avis du rédacteur, non testé) :**
- **Dans le montage actuel**, le générateur de tête dispose des points de la tête de la créature. Il n'a alors pas besoin de générer les ancres : l'encodeur des champs les donne, presque au niveau de la cible. La tête nette se trouve dans ce cas sans aucun entraînement. Le décodage avec ces codes (`tête_encodeur`) est à faire valider sur les 52 créatures de validation, à la résolution 256, sur Kaggle.
- **Pour une vraie génération, sans les points de la tête**, la leçon est d'un autre ordre. Il faut générer les points de la tête, ou un nuage dense, puis l'encoder, plutôt que générer directement les latents des ancres, que le flot ne tient pas (§21).
- Avant de choisir, il faut trancher ce qu'on attend du générateur de tête : partir des points de la créature, ou s'en passer.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 23. La tête encodée sur les créatures de validation (2026-12-13, sur CPU, sans Kaggle)

**La décision** (après le §22) : le générateur de tête part des points de la créature. On valide donc la tête que donne l'encodeur des champs, sans optimisation, dans les conditions de mesure du §11 : les 60 créatures de validation, la référence `kaggle058_val`, la résolution 256.

**Le test.** Le noyau du §11 (v15) avait déjà sauvé à la résolution 256 les nuages `cible`, `généré` et `sans_z` de ces 60 créatures. On n'a donc décodé sur CPU que la source `tête_encodeur`, définie comme au §22, avec la nouvelle option `--sources` de `scripts/head_encoder_ceiling.py` : environ 2 h de CPU, rien d'envoyé sur Kaggle.
- Une créature sans tête garde le nuage `cible` du §11, comme le fait `eval_head_flow.py`.
- Les ancres retombent aux places des cibles à 0,0035 près.
- Les nuages du §11 et le nouveau nuage sont réunis dans un fichier, puis mesurés ensemble par `head_code_flow.py`.
- La mesure retrouve exactement les chiffres du §11 pour `généré` et `cible`, ce qui confirme que les deux décodages se comparent.

**Têtes** (52 créatures retenues, 8 écartées par la mesure comme au §11) :

| Source | Chamfer | Hors > 0,02 | Perdu > 0,03 | Épaisseur | Tête reconnue |
|---|---|---|---|---|---|
| `cible` | 0,0319 | 14 % | 8 % | 0,0022 | 90 % |
| **`tête_encodeur`** | **0,0328** | **19 %** | **11 %** | **0,0022** | **87 %** |
| `généré` (§11, époque 150) | 0,0618 | 61 % | 39 % | 0,0024 | 71 % |
| `sans_z` | 0,0682 | 65 % | 45 % | 0,0023 | 60 % |
| `appendage_v1` | 0,0509 | 58 % | 22 % | 0,0087 | 63 % |

Les vraies têtes ont une épaisseur de 0,0036.

**Créature par créature :**
- le Chamfer de `tête_encodeur` vaut en médiane 1,03 fois celui de la cible (quartiles 0,97 et 1,08) ;
- 46 créatures sur 52 restent à moins de 1,2 fois la cible, contre 9 pour `généré` ;
- la tête encodée fait mieux que la tête générée sur 45 créatures sur 52 ;
- une créature n'a aucune tête encodée (moins de 10 points dans la zone de la tête) ; elle compte comme une tête perdue.

**Sur la planche :** la tête encodée garde ce que la tête générée efface. Les oreilles et le museau de l'animal 9e47c14f, les cornes de l'animal 825e7ddb et le bord de la casquette du humanoïde b80a1870 sont rendus comme dans la cible.

**Lecture.**
- **Pour la première fois, un modèle rend des têtes nettes sur des créatures qu'il n'a jamais vues** : 87 % de têtes reconnues et un Chamfer de 0,033. C'est à 3 points et 3 % de la cible, contre 71 % et 0,062 pour le meilleur générateur de tête.
- **Aucun entraînement n'est nécessaire** : ce sont les champs de l'essai 15, tels quels.
- **L'épaisseur reste faible** (0,0022 contre 0,0036 pour les vraies têtes), comme pour la cible. Cette limite vient des champs eux-mêmes, pas de la façon de produire la tête.

**Ce que ça suggère (avis du rédacteur, non testé) :**
- La décision de l'utilisateur, « pas de nouvelle méthode de fusion de tête tant qu'aucun modèle ne dessine de visages nets », peut se réexaminer. Le chemin « points de la tête → encodeur des champs de l'essai 15 → décodage » en dessine, avec le décodage à la résolution 256.
- La suite naturelle est de brancher ce chemin là où le pipeline a besoin d'une tête, à la place du générateur de tête. C'est à décider par l'utilisateur, qui connaît le pipeline cible.
- Le générateur de tête par flot (§10 à §19) n'a plus de rôle dans ce montage. Il n'en retrouverait un que pour une génération sans points de tête, où il faudrait générer les points avant de les encoder (§22).

## 24. Proposition de branchement : la passe visage par encodage (2026-12-13, rien n'est encore lancé)

**Le point de départ.** Le rapport sur la fusion des têtes (§10, décision du 2026-12-09) a arrêté les essais de fusion. Il disait : « le prochain levier est la netteté de surface ou la passe visage, pas la méthode de fusion ». Toutes les pistes butaient sur un dessinateur flou, `appendage_v1` ou le modèle de tête dense en pause (`pipeline/face_pass.generate_head`). Le §23 en fournit un net, à condition de partir de points réels de tête. Dans une chimère, ces points existent : ce sont ceux des parents, tirés d'une bibliothèque fixe.

**Le branchement proposé (avis du rédacteur, non testé) :** remplacer le dessinateur de la passe visage par l'encodeur des champs.
1. **Tête de chaque parent.** On fait passer les vrais points du parent dans l'encodeur de l'essai 15, **sans optimisation** (§22-§23), et on garde les codes de ses os de tête.
2. **Tête de l'enfant.** On applique la fusion directe (`pipeline/field_blend.blended_logit`), qui reste la méthode de fusion la plus propre (fusion des têtes, §9), restreinte aux os de tête. On décode à la résolution 256.
3. **Assemblage.** On pose cette tête sur le corps de la chimère, quelle que soit la méthode du corps (fusion directe ou générateur), avec le fondu radial au cou qui existe déjà (`pipeline/face_pass.blend_head`).

**Ce que ça apporte :**
- **Une tête nette sans entraînement :** au poids 100/0, la tête est celle du parent encodé, soit environ 87 % de reconnaissance d'après le §23.
- **Plus besoin de l'optimisation des codes.** Elle demandait les étiquettes d'occupation du parent, donc seuls les parents de la bibliothèque y avaient accès. L'encodeur seul accepte n'importe quel parent qui a un nuage de points et un squelette, et il coûte un seul passage au lieu de 50 pas d'Adam.
- **Rien de neuf côté fusion :** la règle de l'utilisateur sur les méthodes de fusion est respectée, puisqu'on reprend la fusion directe telle quelle.

**Ce que ça ne règle pas :**
- **Les traits fantômes à 50/50.** La fusion directe fait toujours la moyenne de deux champs sans correspondance (fusion des têtes, §2). Netteté et mélange sont deux problèmes distincts : seul le premier est réglé.
- **L'épaisseur des têtes**, un peu faible (§23), qui vient des champs eux-mêmes.
- **Le changement d'essai.** Les mesures de fusion du §9 utilisaient les champs de l'essai 14 ; il faut les refaire avec ceux de l'essai 15.

**Premier test proposé : aucune nouvelle ligne de code.** `scripts/head_plates.py` accepte déjà `--config`, `--checkpoint` et `--refine` ; avec `--refine 0`, `refine_codes` rend les codes de l'encodeur tels quels.
- **Le test :** la fusion directe sur les 14 couples × 5 poids du §9 de la fusion des têtes, avec les champs de l'essai 15, en `--refine 0` puis en `--refine 50`.
- **Coût estimé :** environ 1 h de GPU sur Kaggle, ou plusieurs heures sur CPU.
- **On regarde :** la corrélation poids / part, le contrôle à 100/0, les grumeaux et les têtes d'un seul morceau.
- **Critère :** `--refine 0` doit rester à moins de 0,02 de `--refine 50` sur la corrélation et sur le contrôle. Si c'est le cas, l'assemblage de l'étape 3 vient ensuite.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 25. Préparation du test de fusion directe avec les champs encodés (2026-12-13, rien n'est encore envoyé)

**La question** (§24) : en fusion directe, les codes de l'encodeur seul (`--refine 0`) donnent-ils des chimères aussi bonnes que les codes optimisés (`--refine 50`), avec les champs de l'essai 15 ?

**Ce qui est fait :** aucune ligne de code nouvelle. `scripts/head_plates.py` reçoit seulement les champs de l'essai 15 (`--config configs/fields_trial15.yaml --checkpoint checkpoints/fields_trial15/model_epoch_080.pt`). Les couples et leurs étiquettes d'occupation sont déjà en ligne, dans le jeu d'évaluation.

**Contrôle sur CPU :** un couple à basse résolution (64, 4 096 points), en `--refine 0`, tourne de bout en bout en 54 s et rend les mesures habituelles.

**Noyau Kaggle prévu** (une session, plafond de 180 min). Deux passages de `head_plates.py` sur les 14 couples × 5 poids de la fusion des têtes (§9), à la résolution 256 :
1. avec `--refine 0`, sorties dans `out/enc/` ;
2. avec `--refine 50`, sorties dans `out/refine/`.

**Durée estimée :** environ 1 h 50. Le §9 de la fusion des têtes avait mesuré 210 enfants en 2 h 45 ; ici, il y en a 140.

**Ce qu'il faudra envoyer :** une nouvelle version du paquet de code `creature-body-code`, de 25,1 Mo. Il contient le code suivi par git et les champs de l'essai 15 (27 Mo non compressés), sans aucune donnée.

**Lecture prévue :**
- **Critère du §24 :** sans optimisation, la corrélation poids / part et le contrôle à 100/0 restent à moins de 0,02 des valeurs avec optimisation.
- **On compare aussi :** les grumeaux, les têtes d'un seul morceau, et les chiffres de l'essai 14 du §9 (directe : 0,928 et 0,920).
- **Si le critère tient**, l'étape suivante est l'assemblage de la passe visage (§24, étape 3).

## 26. Résultats de la fusion directe avec les champs encodés (2026-12-13, Kaggle, noyau v20)

**Le passage :** le noyau v20 a traité 140 enfants en 2 h 05 de GPU (7 506 s). Les deux commandes se terminent sans erreur (codes de sortie 0 et 0) et aucun enfant ne manque. Les sorties sont dans `build/kaggle_e9/out/out/{enc,refine}/`.

**Fusion directe, 14 couples × 5 poids, résolution 256 :**

| Mesure | Essai 15, `--refine 0` (encodeur seul) | Essai 15, `--refine 50` | Essai 14, §9 |
|---|---|---|---|
| Corrélation poids / part de tête | 0,922 | 0,928 | 0,928 |
| Contrôle à 100/0 | 0,925 | 0,921 | 0,920 |
| Grumeaux moyens (enfants) | 5,1 | 4,96 | 4,5 |
| Grumeaux moyens (parents) | 5,79 | 5,93 | — |
| Têtes d'un seul morceau | 6/70 | 5/70 | 8/70 |
| Part au seuil mélangé | 0,067 | 0,099 | — |

**Verdict au regard du critère du §24 : le critère tient.**
- La corrélation n'est qu'à 0,005 de la version optimisée, le contrôle à 0,004, dans un sens comme dans l'autre. Les deux écarts restent bien sous le seuil de 0,02.
- Sans optimisation, la fusion directe garde donc sa qualité, et ce pour un seul passage de l'encodeur au lieu de 50 pas d'Adam.

**Par rapport à l'essai 14 :** les champs de l'essai 15 donnent la même corrélation et le même contrôle. Ils laissent un peu plus de grumeaux (5,0 contre 4,5) et un peu moins de têtes d'un seul morceau (5 ou 6 contre 8 sur 70). Les parents de l'essai 15 ont eux-mêmes environ 5,8 à 5,9 morceaux : ces grumeaux viennent des champs, pas de la fusion. Les enfants en ont même un peu moins que leurs parents.

**Ce que ce test ne mesure pas :**
- **La netteté du visage dans la chimère :** les mesures portent sur la part de tête et la forme en morceaux, pas sur la reconnaissance.
- **Les traits fantômes à 50/50**, qui restent présents (§24).

**Étape suivante proposée :** l'assemblage de la passe visage (§24, étape 3). Il s'agit de prendre la tête encodée du parent dominant, de la poser sur le corps de la chimère avec `pipeline/face_pass.blend_head`, puis de mesurer la reconnaissance de la tête dans l'enfant.
- **Préparation et contrôle :** sur CPU.
- **Mesure complète :** elle demandera un nouveau passage sur Kaggle, soumis à l'accord de l'utilisateur.

## 27. Préparation de l'assemblage de la passe visage (2026-12-13, rien n'est encore envoyé)

**La question** (§24, étape 3) : poser la tête encodée d'un parent sur le corps de la chimère donne-t-il un enfant dont la tête est nette et bien raccordée au cou ?

**Ce qui est fait** (commit 33c1e88) :
- `pipeline/face_pass.paste_head` assemble la tête. On retire de l'enfant les points dont l'os le plus proche est un os de tête, puis on y pose la tête du parent, déplacée sans changement d'échelle de son segment cou → bout de tête vers celui de l'enfant. Une bande de cou (`neck_band`) laisse la tête du parent mordre sur le cou de l'enfant.
- `scripts/head_plates.py --face-pass 0,0.03` ajoute une méthode « face pass » par largeur de bande. Le corps est celui de la fusion directe. La tête est celle du **parent dominant**, c'est-à-dire celui qui pèse le plus dans la partie de la tête (le premier en cas d'égalité, donc à 50/50).
- Nouvelle mesure `neck_pieces`, pour toutes les méthodes : le nombre de morceaux de la tête avec son cou (bande de 0,05). Une tête décollée de son cou y compte à part.
- Trois tests nouveaux. La suite complète passe : 511 tests réussis, 2 ignorés.

**Écart avec le §24 :** je n'utilise pas `blend_head`. Son fondu suit une sphère de rayon fixe (0,25), alors que la zone de tête des mesures suit les os et varie beaucoup d'une créature à l'autre. La coupe suit donc la même zone de tête que les mesures.

**Contrôle sur CPU** (un couple, résolution 64, 4 096 points, 55 s) : le passage tourne de bout en bout.

| Poids | Morceaux, directe | Morceaux, passe visage | Cou, directe | Cou, passe visage (bande 0 / 0,03) |
|---|---|---|---|---|
| 100/0 | 3 | 6 | 3 | 7 / 6 |
| 80/20 | 1 | 8 | 1 | 7 / 6 |
| 50/50 | 9 | 9 / 8 | 5 | 6 / 5 |
| 20/80 | 5 | 3 / 6 | 3 | 2 / 2 |

- **Prudence :** à cette résolution, les têtes des parents ont déjà 4,5 morceaux en moyenne, et un seul couple ne permet aucune conclusion. Les écarts à 100/0 et 80/20 montrent pourtant qu'il faudra surveiller le raccord.
- **La part de tête perçue** suit le parent dominant, comme prévu (0,98 à 0,99 pour lui). La corrélation poids / part devient donc une marche : elle ne sert plus de critère pour cette méthode.

**Noyau Kaggle prévu** (une session, plafond de 120 min) : `head_plates.py` avec les champs de l'essai 15, `--refine 0 --face-pass 0,0.03`, à la résolution 256, sur les 14 couples × 5 poids. Le passage refait aussi la fusion directe, qui sert de témoin pour `neck_pieces`.
- **Durée estimée :** environ 1 h 05. La fusion directe en `--refine 0` a pris environ la moitié des 2 h 05 du noyau v20, et le collage ne décode rien de plus.
- **À envoyer :** une nouvelle version du paquet de code `creature-body-code`, de 25,1 Mo (25 071 755 octets). Elle contient le code suivi par git et les champs de l'essai 15, sans aucune donnée.

**Lecture prévue :**
- **Raccord :** `neck_pieces` et les morceaux de la passe visage, comparés à ceux de la fusion directe et à ceux des têtes des parents (`parent_mean_pieces`).
- **Netteté :** la distance de Chamfer au parent dominant, comparée à celle de la fusion directe, à chaque poids.
- **Choix de la bande** (0 ou 0,03) : celle qui donne le moins de morceaux au cou.
- **Critère proposé :** la passe visage garde au plus 0,5 morceau de cou de plus que la fusion directe, avec une Chamfer au parent dominant au moins deux fois plus faible aux poids 80/20 et 20/80.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 28. Résultats de la passe visage (2026-12-13, Kaggle, noyau v21)

**Le passage :** 70 enfants par méthode, traités en 56 min de GPU (3 389 s). Le code de sortie est 0 et aucun enfant ne manque. Les sorties sont dans `build/kaggle_e10/out/out/face/`. Les chiffres de la fusion directe sont identiques à ceux du noyau v20 en `--refine 0` (§26) : le témoin est donc fiable.

**Résumé, 14 couples × 5 poids, résolution 256 :**

| Mesure | Fusion directe | Passe visage, bande 0 | Passe visage, bande 0,03 |
|---|---|---|---|
| Part du parent dominant à 100/0 | 0,925 | 0,983 | 0,983 |
| Morceaux de la tête | 5,10 | 5,67 | 5,47 |
| Morceaux de la tête avec son cou | 4,60 | 5,41 | 5,53 |
| Têtes d'un seul morceau | 6/70 | 6/70 | 6/70 |

**Par poids** (Chamfer au parent dominant : médiane ; morceaux : moyennes) :

| Poids | Chamfer, directe | Chamfer, passe (bande 0) | Morceaux, directe | Morceaux, passe | Cou, directe | Cou, passe (bande 0 / 0,03) |
|---|---|---|---|---|---|---|
| 100/0 | 0,0141 | 0,0001 | 4,71 | 3,64 | 3,71 | 5,14 / 4,79 |
| 80/20 | 0,0483 | 0,0069 | 4,21 | 5,07 | 4,64 | 4,79 / 4,36 |
| 50/50 | 0,0914 | 0,0088 | 4,14 | 5,57 | 5,29 | 4,86 / 4,79 |
| 20/80 | 0,0824 | 0,0013 | 5,50 | 6,71 | 4,07 | 5,29 / 6,00 |
| 0/100 | 0,0137 | 0,0002 | 6,93 | 7,36 | 5,29 | 7,00 / 7,71 |

**Verdict au regard du critère du §27 : il n'est tenu qu'à moitié.**
- **Netteté : tenue.** À 80/20 et 20/80, la distance de Chamfer au parent dominant est 7 fois plus faible (0,0069 contre 0,0483) et 60 fois plus faible (0,0013 contre 0,0824). La tête de la chimère est bien celle d'un parent, sans traits fantômes, y compris à 50/50.
- **Raccord : pas tenu.** La passe visage compte 0,8 morceau de cou de plus que la fusion directe avec la bande 0, et 0,9 de plus avec la bande 0,03, au lieu de 0,5 au plus. Le cou se dégrade sur 37 enfants sur 70 avec la bande 0 (s'améliore sur 23) ; avec la bande 0,03, il se dégrade sur 40 (s'améliore sur 22).

**Ce qui désigne la coupe elle-même :** à 100/0 et 0/100, la tête collée est celle du parent seul, sur son propre squelette. La Chamfer le confirme (0,0001 et 0,0002). Le cou s'y dégrade pourtant le plus : 5,14 contre 3,71, et 7,00 contre 5,29. La forme des deux parents n'y est pour rien. Les deux coupes suivent deux règles différentes :
- on retire de l'enfant ce qui est le plus proche des os de tête **de l'enfant** ;
- on prend dans le parent ce qui est le plus proche des os de tête **du parent** (`parent_head_joints`, qui englobe aussi leurs sous-arbres).

Les deux zones ne sont pas complémentaires : il reste au cou des trous ou des recouvrements, que la bande de 0,03 ne comble pas.

**Correction proposée :** déplacer d'abord **tout** le nuage du parent sur le segment de tête de l'enfant, puis y prendre les points que la zone de tête **de l'enfant** désigne. Les deux coupes suivent alors la même règle.
- **À 100/0**, la coupe devient exactement complémentaire, et le raccord doit rejoindre celui de la fusion directe.
- **Aux poids mélangés**, il ne reste que l'écart de forme entre le cou du corps et celui du parent.
- **Coût :** quelques lignes dans `paste_head`, testables sur CPU. On contrôle d'abord sur CPU, sur quelques couples à 100/0, que le cou rejoint la fusion directe, avant tout nouveau passage sur Kaggle.

## 29. Correction de la passe visage : de la coupe au champ (2026-12-13, sur CPU, rien n'est encore envoyé)

**1. La coupe commune ne corrige rien.** J'ai fait suivre aux deux coupes la même règle (§28) : tout le nuage du parent est déplacé, puis on y prend la zone de tête de l'enfant (`paste_head(..., cut="child")`). Le contrôle porte sur 4 couples à la résolution 128, 16 384 points, et compare les morceaux de la tête avec son cou :

| Méthode | Tous poids | 100/0 |
|---|---|---|
| Fusion directe | 5,55 | 4,75 |
| Collage, coupe de l'enfant (bande 0 / 0,03) | 6,40 / 6,00 | 8,00 / 7,00 |
| Collage, coupe du parent (bande 0 / 0,03) | 6,20 / 6,05 | 7,75 / 6,50 |

**2. La vraie cause : le nuage du parent.** À 100/0, la tête collée a exactement le nombre de morceaux de la tête du parent : 10, 4, 5 et 7 sur les 4 couples. Avec le même nombre de points, la fusion directe du même champ n'en a que 3 ou 4. La surface que le parent tire de son propre champ, sur son propre squelette, est plus grumeleuse que celle que la fusion directe tire de ce même champ. Coller ce nuage, c'est coller ses grumeaux.

**3. Mise au point sur la netteté du §28.** La distance de Chamfer quasi nulle du collage (0,0001 à 100/0) est en partie un artefact : la référence de la mesure est justement le nuage du parent qu'on colle. Une méthode qui passe par le champ a pour plancher la fusion directe à 100/0, soit 0,0141 à la résolution 256 et 0,0165 ici.

**4. La passe visage sur le champ** (commit 1c4a151) :
- **`face_logit` :** une requête dont l'os le plus proche est un os de tête tenu par le parent dominant lit le champ de ce seul parent, ramené dans son squelette comme dans la fusion directe ; les autres requêtes lisent la fusion directe. À 100/0, c'est exactement la fusion directe (testé).
- **`own_head_skeleton` :** les articulations de tête de l'enfant prennent la place de celles du parent dominant, déplacées sans changement d'échelle sur l'attache de l'enfant et sa direction attache → bout. Le corps ne bouge pas.
- **`head_plates.py --face-field field,own`** mesure le champ seul (`face field`) et le champ sur le squelette de tête du parent dominant (`face field own`).
- La suite complète passe : 514 tests réussis, 2 ignorés.

**Contrôle sur CPU** (mêmes 4 couples, résolution 128) — Chamfer au parent dominant (médiane), morceaux de la tête, puis de la tête avec son cou :

| Poids | Fusion directe | Champ seul | Champ + squelette du parent |
|---|---|---|---|
| 100/0 | 0,0165 / 3,50 / 4,75 | identique | identique |
| 80/20 | 0,0363 / 7,75 / 5,25 | 0,0362 / 6,50 / 5,00 | 0,0273 / 3,25 / 4,00 |
| 50/50 | 0,0576 / 3,25 / 4,25 | 0,0566 / 7,00 / 5,75 | 0,0255 / 5,00 / 4,75 |
| 20/80 | 0,0993 / 7,50 / 7,00 | 0,0978 / 6,50 / 5,75 | 0,0925 / 5,50 / 4,00 |
| 0/100 | 0,0335 / 6,50 / 6,50 | identique | identique |
| Moyenne | — / 5,70 / 5,55 | — / 6,00 / 5,55 | — / 4,75 / 4,80 |

**Ce que ça montre :**
- **Le flou des têtes de chimère vient surtout du squelette de tête mélangé**, pas de la moyenne des champs. Lire le seul champ du parent dominant ne change presque rien à la distance de Chamfer (0,0362 contre 0,0363 à 80/20). Lui rendre aussi son squelette de tête la divise par 2,3 à 50/50 (0,0255 contre 0,0576) et rapproche du plancher de 100/0.
- **Le raccord tient**, et il est même meilleur : 4,80 morceaux de cou contre 5,55 pour la fusion directe, et 4,75 morceaux de tête contre 5,70. Le champ reste continu de part et d'autre du cou, contrairement au collage de nuages.
- **20/80 reste faible** (0,0925). Sur 4 couples, je ne peux pas dire si c'est une vraie limite (par exemple un parent dominant qui ne tient pas toute la tête de l'enfant) ou du bruit.

**Prochain passage proposé sur Kaggle :** `head_plates.py --refine 0 --face-field own` sur les 14 couples × 5 poids, à la résolution 256, avec la fusion directe comme témoin.
- **Durée estimée :** environ 1 h 50, plafond de 150 min.
- **À envoyer :** une nouvelle version du paquet `creature-body-code`, de 25,1 Mo (25 072 994 octets). Elle contient le code suivi par git et les champs de l'essai 15, sans aucune donnée.
- **Critère proposé :** morceaux de cou au plus égaux à ceux de la fusion directe (+0,2), et Chamfer au parent dominant au moins 1,5 fois plus faible qu'en fusion directe aux poids 80/20, 50/50 et 20/80.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 30. Résultats de la passe visage sur le champ (2026-12-13, Kaggle, noyau v22)

**Le passage :** 70 enfants par méthode, traités en 2 h 00 de GPU (7 217 s). Le code de sortie est 0 et aucun enfant ne manque. Les sorties sont dans `build/kaggle_e11/out/out/own/`. Le témoin de fusion directe redonne exactement les chiffres des noyaux v20 et v21.

**Résumé, 14 couples × 5 poids, résolution 256 :**

| Mesure | Fusion directe | Passe visage sur le champ (`face field own`) |
|---|---|---|
| Corrélation poids / part de tête | 0,922 | 0,887 |
| Contrôle à 100/0 | 0,925 | 0,927 |
| Morceaux de la tête | 5,10 | 4,93 |
| Morceaux de la tête avec son cou | 4,60 | 4,30 |
| Têtes d'un seul morceau | 6/70 | 7/70 |

**Par poids** (Chamfer au parent dominant : médiane ; morceaux : moyennes) :

| Poids | Chamfer, directe | Chamfer, passe | Rapport médian par enfant | Morceaux, directe / passe | Cou, directe / passe |
|---|---|---|---|---|---|
| 100/0 | 0,0141 | 0,0141 | — | 4,71 / 4,50 | 3,71 / 3,43 |
| 80/20 | 0,0483 | 0,0317 | 0,74 | 4,21 / 4,07 | 4,64 / 3,93 |
| 50/50 | 0,0914 | 0,0593 | 0,56 | 4,14 / 4,86 | 5,29 / 4,57 |
| 20/80 | 0,0824 | 0,0678 | 0,85 | 5,50 / 4,36 | 4,07 / 4,43 |
| 0/100 | 0,0137 | 0,0126 | — | 6,93 / 6,86 | 5,29 / 5,14 |

Sur les 42 enfants aux poids mélangés, la passe rapproche la tête du parent dominant pour 35 d'entre eux. Le cou s'améliore sur 19 enfants, reste égal sur 5 et se dégrade sur 18.

**Verdict au regard du critère du §29 : tenu pour le raccord, tenu pour la netteté à 80/20 et 50/50, pas à 20/80.**
- **Raccord : tenu.** Le cou compte 4,30 morceaux contre 4,60 pour la fusion directe, avec un léger recul à 20/80 seulement (4,43 contre 4,07). C'est le premier assemblage qui ne dégrade pas le cou.
- **Netteté : tenue à moitié.** Les Chamfer médianes baissent de 1,52× à 80/20 et de 1,54× à 50/50, mais de 1,22× seulement à 20/80. À 50/50, il n'y a plus de traits fantômes, puisque la tête vient d'un seul parent.
- **Plancher :** la tête de la passe reste loin du plancher de 100/0 (0,014). Le gain est réel, mais partiel.
- **La corrélation poids / part baisse** (0,887) : c'est attendu, puisque la tête suit le parent dominant au lieu de suivre le poids.

**Petite anomalie :** aux poids purs, la passe devrait être exactement la fusion directe. C'est le cas pour 23 enfants sur 28, mais 5 diffèrent légèrement : leur nombre de points de tête change de 0,1 % à 14 %. La cause probable est une articulation de tête ou d'attache que le parent dominant ne tient pas entièrement, ce qui fait bouger son squelette de tête. Ce n'est pas encore vérifié.

**Hypothèse pour 20/80 :** les couples sont ordonnés, et la zone de tête de l'union part de la tête la plus haute (`head_zone`). Quand le second parent domine, une partie de sa tête peut tomber hors de cette zone, ou n'y être tenue que comme porteur. La passe ne la lit alors qu'en partie. Un diagnostic sur CPU, sans décodage, peut le vérifier : la part des articulations de tête du parent dominant qui tombent dans la zone de tête de l'union, mise en regard du rapport de Chamfer de chaque enfant.

## 31. Diagnostic de la faiblesse à 20/80 (2026-12-14, sur CPU, sans Kaggle)

**L'outil** (commit d4d63d6, `scripts/face_pass_coverage.py`) travaille sur les squelettes seuls, sans décodage. Pour chacun des 14 couples et chaque parent, il mesure :
- la part de sa propre tête (`own_head_top` et son sous-arbre) que la zone de tête de l'union tient comme membre ;
- la part de la zone de tête qu'il tient lui-même (`zone_held`) ;
- son rôle aux deux bouts du segment de tête ;
- le déplacement des articulations par `own_head_skeleton` aux poids purs.

Il met ces valeurs en regard du rapport de Chamfer de chaque enfant du noyau v22 (passe visage / fusion directe). Résultats dans `build/local_face/coverage.json`.

**1. L'hypothèse du §30 est réfutée.**
- **Couverture :** la zone de tête couvre toujours 100 % de la tête du parent dominant, sur les 14 couples.
- **Rôles :** le parent dominant est membre aux deux bouts du segment, à une exception près (une attache portée).
- **Déplacement :** `own_head_skeleton` ne bouge aucune articulation aux poids purs.

**2. La vraie cause : la tête de l'enfant garde aussi les os de tête de l'autre parent.** La zone de tête de l'union réunit les deux têtes. Quand le parent dominant n'en tient qu'une petite part (une seule articulation sur 7, sur 6 ou sur 24 pour certains parents à tête d'un seul os), les autres os de la zone restent ceux de l'autre parent. Ils sont réduits à son poids, mais ils sont bien présents, et la passe ne les touche pas : les requêtes qui en sont proches lisent toujours la fusion directe, c'est-à-dire le champ de l'autre parent. On ajoute une tête, on n'en retire aucune.

Rapport de Chamfer de l'enfant en fonction de la part de la zone tenue par le parent dominant (42 enfants aux poids mélangés) :

| Part de la zone tenue par le dominant | Enfants | Rapport médian | Enfants gagnant plus de 10 % |
|---|---|---|---|
| moins de 0,3 | 10 | 0,98 | 3 |
| 0,3 à 0,7 | 15 | 0,58 | 14 |
| 0,7 et plus | 17 | 0,46 | 14 |

La corrélation de Spearman vaut −0,52 (p = 0,0004). Le 20/80 paraît plus faible parce que, dans les couples choisis à la main, le second parent est plus souvent celui qui a une tête d'un seul os : 4 des 5 échecs à 20/80 en sont.

**3. L'anomalie aux poids purs n'en est pas une.** J'ai recalculé sur CPU, pour deux enfants concernés (d3ea521c à 0/100, 6e6920f4 à 100/0), le champ de la fusion directe et celui de la passe, sur 20 000 requêtes près du squelette. L'écart est exactement nul et aucun signe ne change. Les petites différences du noyau v22 viennent de l'arithmétique du GPU, qui dépend de la taille des lots décodés (la passe ne décode que les requêtes de tête). La méthode n'est pas en cause.

**Correction proposée :** dans l'enfant de la passe visage, détacher de la zone de tête les articulations que le parent dominant ne tient pas. Leurs os disparaissent du squelette, aussi bien pour la recherche de l'os le plus proche que pour la fusion. Les requêtes de la tête retombent alors sur les os de tête du parent dominant, ou sur le cou.
- **Coût :** quelques lignes dans `pipeline/face_pass.py`, testables sur CPU.
- **Contrôle :** sur CPU, d'abord sur les couples à tête d'un seul os, où le gain attendu est le plus net.

## 32. État de l'art : où le modèle mériterait d'être amélioré (2026-12-14)

**Méthode :** je pars des quatre faiblesses mesurées dans ce rapport, et je cherche pour chacune ce que la littérature récente propose. Les articles ont été lus à travers leurs résumés et leurs pages de projet, pas en entier : leurs chiffres ne sont pas repris ici. Les propositions sont classées de la moins chère à la plus chère ; aucune n'est lancée.

### 32.1 Le modèle du projet, situé dans la littérature

- **Les champs par os de `BoneFieldAE`** suivent la lignée de NASA (Deng et al., ECCV 2020) : une fonction d'occupation par partie, évaluée dans le repère de son os. Ils y ajoutent des ancres locales, avec une position et un latent chacune, ce qui les rapproche des représentations à latents locaux (grilles, ensembles de vecteurs).
- **La fusion directe** (`pipeline/field_blend.py`) reprend explicitement CharacterMixer (Zhan, Fu et Ritchie, Eurographics 2024). Une distance signée par os, une correspondance hiérarchique entre les deux squelettes, et une interpolation linéaire des champs des os appariés. Les os d'un seul parent sont « virtuels ».
- **Le générateur de codes** (`code_flow`, puis les flots de tête des §10 à §17) est une génération dans un espace latent structuré, comme 3DShape2VecSet (Zhang et al., SIGGRAPH 2023) ou TRELLIS (Xiang et al., 2024). La structure y est le squelette, au lieu d'un ensemble libre de vecteurs ou de voxels.

Le projet n'est donc pas en retard sur la représentation. Ses faiblesses sont ailleurs.

### 32.2 Faiblesse 1 : le générateur de latents ne tire que des têtes plausibles, pas la bonne (§11 à §22)

**Ce qu'on a mesuré :** tous les flots plafonnent entre 60 et 71 % de reconnaissance, même sur des créatures apprises. Les latents d'ancre portent la perte (§20). Le flot en tire des versions aussi éloignées entre elles qu'elles le sont de la cible (§21). L'encodeur, qui lit ces latents dans des points réels, atteint 87 % (§23).

**Ce que fait la littérature :**
- **Génération en cascade :** d'abord la structure, ensuite les détails conditionnés par elle.
  - SALAD (Koo et al., ICCV 2023) diffuse d'abord la place des parties, puis leurs latents propres conditionnés par cette place.
  - TRELLIS génère d'abord les voxels occupés, puis un latent par voxel.
  - LION (Zeng et al., NeurIPS 2022) sépare un latent global et des « points latents » qui portent le détail.
- **Génération guidée par un exemple réel retrouvé dans une bibliothèque :** Phidias (ICLR 2025) et, au niveau des parties, PartRAG (2026) conditionnent la génération sur un modèle 3D retrouvé. Le générateur décide jusqu'où il le suit.

**Ce que ça suggère pour le projet :**
- **a. Récupérer une tête au lieu de la générer** : le coût le plus bas, et le plus en accord avec nos mesures. On choisit dans la bibliothèque la tête la plus proche (par le squelette de tête ou par un critère donné), on l'encode, puis on la pose par la passe visage. C'est exactement le chemin qui atteint 87 %. Pour une chimère, la tête retrouvée est simplement celle d'un parent : c'est ce que fait déjà la passe visage.
- **b. Cascade positions → latents** pour un générateur de tête : un premier flot pour les positions des ancres, un second pour les latents, conditionné par les positions. C'est l'ordre de SALAD et de TRELLIS, qui n'a pas été essayé ici : les « deux étapes » du §16 étaient deux phases d'entraînement du même flot. Coût : un nouvel entraînement, de l'ordre de 3 à 7 h de Kaggle.
- **c. Guidage par un exemple**, dans l'esprit de Phidias : le flot reçoit les latents encodés d'une tête retrouvée et apprend à s'en écarter. Plus coûteux, et seulement utile si l'on veut des têtes nouvelles plutôt que des têtes existantes.

### 32.3 Faiblesse 2 : les têtes de chimère sont floues, et leurs os se mélangent (§26 à §31)

**Ce qu'on a mesuré :**
- Le flou vient surtout du squelette de tête mélangé, pas de la moyenne des champs (§29).
- L'union garde les os de tête des deux parents (§31).
- Avec la tête du parent dominant sur son propre squelette, la tête est 1,5 fois plus nette à 80/20 et 50/50 (§30).

**Ce que fait la littérature :**
- **CharacterMixer** classe les correspondances d'os : un pour un (« contraint »), un pour plusieurs (« lâche »), un pour rien (« virtuel »). Il n'interpole linéairement que les champs des os appariés. Nos ghosts de tête sont la limite connue de cette interpolation : deux têtes sans correspondance de traits ne se moyennent pas proprement.
- **SPAGHETTI** (Hertz et al., 2022) et **SALAD** mélangent des parties de deux formes puis passent par un réseau de « mélange » (SPAGHETTI) ou par une passe de raffinement par diffusion (SALAD) qui rend la forme cohérente. C'est l'équivalent, pour les parties, de notre SDEdit, mais sur les latents au lieu des points.

**Ce que ça suggère pour le projet :**
- **a. Finir la passe visage** (détachement des os de l'autre parent, §31, en cours de contrôle). C'est la voie la moins chère et la plus avancée.
- **b. Raffiner les latents de tête de la chimère** par une passe de bruit puis de débruitage dans le générateur de codes, à la manière de SALAD. Nos SDEdit sur les points ont échoué parce que le modèle de points floute (§1). Sur les latents, on garderait la netteté des champs. C'est une nouvelle méthode de fusion des têtes : la règle de l'utilisateur (§10 du rapport de fusion) l'interdisait tant qu'aucun modèle ne dessinait de têtes nettes. L'encodeur en dessine désormais (§23), mais la décision revient à l'utilisateur.

### 32.4 Faiblesse 3 : les surfaces des champs sont grumeleuses et un peu minces (§23, §26, §29)

> **Note du §33 :** les grumeaux étaient un artefact de la mesure `pieces` (seuil de liaison trop court). Avec un seuil calibré, 22 têtes de parents sur 24 sont d'un seul morceau. Seule l'épaisseur reste une vraie faiblesse.

**Ce qu'on a mesuré :**
- Les têtes des parents, tirées de leur propre champ à la résolution 256, ont en moyenne 5,8 morceaux (§26).
- La même tête lue à travers la fusion directe en a moins (§29) : une partie des grumeaux est donc du bruit d'extraction loin des os, que la fusion directe coupe.
- Les têtes encodées sont un peu minces : 0,0022 d'épaisseur contre 0,0036 pour les vraies têtes (§23).

**Ce que fait la littérature :**
- **Pour les parties minces :** Occ-SDF Hybrid (Lyu et al., ICCV 2023) note que les structures minces ont peu de chances d'être échantillonnées. Une perte globale peut alors les effacer. Selon l'article, une distance signée y est plus sujette que l'occupation, d'où son hybride. Notre modèle est déjà en occupation : le levier qui nous concerne est l'échantillonnage. D'autres travaux (sur des vaisseaux ou des coques minces) renforcent l'échantillonnage près de ces structures.
- **Pour l'extraction :** les marching cubes ne gardent pas les arêtes vives. Le dual contouring les garde, et FlexiCubes (Shen et al., SIGGRAPH 2023) en fait une extraction différentiable, réglable pendant l'apprentissage.

**Ce que ça suggère pour le projet :**
- **a. D'abord mesurer, sans rien entraîner :** combien des « morceaux » d'une tête de parent sont de petites îles loin de tout os, que l'on peut enlever par un filtrage des composantes connexes, et combien sont de vraies parties détachées. Si ce sont surtout des îles, un filtrage suffit, et toutes les mesures de morceaux du rapport sont à relire avec lui.
- **b. Puis, si l'épaisseur compte :** tirer plus de requêtes d'occupation près de la surface des os de la tête, dans un prochain entraînement des champs. Le modèle étant déjà en occupation, ajouter une distance signée n'est pas le premier levier.
- **c. L'extraction par FlexiCubes ou dual contouring** ne vaut la peine que si l'on veut des maillages à arêtes vives à la sortie. Pour des têtes en nuages de points, elle ne changerait pas les mesures de ce rapport.

### 32.5 Faiblesse 4 : la zone de tête est définie par une règle sur l'union (§31)

**Ce qu'on a mesuré :** la zone de tête réunit les têtes des deux parents, et quand un parent a une tête d'un seul os, il n'en tient presque rien.

**Ce que fait la littérature :** CharacterMixer construit la correspondance entre squelettes de façon hiérarchique, et traite explicitement les os sans correspondance. PartRAG et SALAD travaillent sur des parties apprises ou annotées plutôt que sur une règle géométrique.

**Ce que ça suggère pour le projet :** rien à entraîner. La correction du §31 (détacher les os que le parent dominant n'a pas) est la version locale de la classe « virtuel » de CharacterMixer. À plus long terme, les parents à tête d'un seul os mériteraient un os de tête plus fin dans leur squelette, mais cela touche les données, pas le modèle.

### 32.6 Classement (avis du rédacteur)

| Rang | Piste | Faiblesse visée | Coût | Entraînement |
|---|---|---|---|---|
| 1 | Finir la passe visage (détachement, §31) | 2, 4 | CPU, puis environ 2 h de Kaggle | Non |
| 2 | Mesurer les îles des surfaces, avec filtrage des composantes | 3 | CPU | Non |
| 3 | Tête retrouvée dans la bibliothèque puis encodée, pour les créatures générées | 1 | CPU, puis environ 1 h de Kaggle | Non |
| 4 | Cascade positions → latents pour le générateur de tête | 1 | 3 à 7 h de Kaggle | Oui |
| 5 | Raffinement des latents de tête des chimères, façon SALAD | 2 | 3 à 7 h de Kaggle | Oui, et décision de l'utilisateur |
| 6 | Échantillonnage renforcé près de la surface des os de tête | 3 | Un nouvel entraînement des champs | Oui |

**Mon avis :** les pistes 1 à 3 ne demandent aucun entraînement et répondent aux trois faiblesses les mieux mesurées. Le générateur de latents (piste 4) est le seul vrai chantier de modèle. Je ne l'ouvrirais qu'une fois décidé si le projet veut des têtes nouvelles ou seulement des têtes existantes bien posées. Dans le second cas, la piste 3 suffit.

### Sources du §32

- [CharacterMixer: Rig-Aware Interpolation of 3D Characters (arXiv 2402.15580)](https://arxiv.org/abs/2402.15580)
- [NASA: Neural Articulated Shape Approximation (arXiv 1912.03207)](https://arxiv.org/abs/1912.03207)
- [3DShape2VecSet (arXiv 2301.11445)](https://arxiv.org/abs/2301.11445)
- [Structured 3D Latents for Scalable and Versatile 3D Generation, TRELLIS (arXiv 2412.01506)](https://arxiv.org/abs/2412.01506)
- [LION: Latent Point Diffusion Models (arXiv 2210.06978)](https://arxiv.org/abs/2210.06978)
- [SALAD: Part-Level Latent Diffusion (arXiv 2303.12236)](https://arxiv.org/abs/2303.12236)
- [SPAGHETTI: Editing Implicit Shapes Through Part Aware Generation (arXiv 2201.13168)](https://arxiv.org/abs/2201.13168)
- [Phidias, reference-augmented 3D generation (ICLR 2025)](https://arxiv.org/html/2409.11406v1)
- [PartRAG: Retrieval-Augmented Part-Level 3D Generation and Editing (arXiv 2602.17033)](https://arxiv.org/html/2602.17033)
- [Occ-SDF Hybrid (arXiv 2303.09152)](https://arxiv.org/pdf/2303.09152.pdf)
- [FlexiCubes: Flexible Isosurface Extraction (arXiv 2308.05371)](https://arxiv.org/abs/2308.05371)

## 33. Les « morceaux » de tête étaient surtout du bruit de mesure (2026-12-14, sur CPU, sans Kaggle)

**La question** (§32, piste 2) : les grumeaux des surfaces sont-ils de petites îles détachées de la tête, qu'un filtrage enlèverait ?

**L'outil** (commit 4d20385, `scripts/head_islands.py`) lit les nuages de tête que les noyaux enregistrent (`*_heads.npz`), à pleine densité, sans rien décoder. Pour chaque morceau sauf le plus grand, il mesure sa part des points et son écart au plus grand, en espacements médians du nuage.

**1. Les morceaux secondaires ne sont pas des îles.** Sur les têtes du noyau v22, ils se tiennent à un écart médian de 2,7 à 2,8 espacements (73 à 81 % à moins de 10 espacements). C'est juste au-dessus du seuil de liaison de `pieces` (`LINK` = 2,5 espacements). Et le plus grand morceau ne tient que 49 % des points en moyenne.

**2. Le seuil de 2,5 coupe des surfaces parfaitement connexes.** J'ai fait 40 tirages aléatoires de 1 024 points, comme le fait la mesure, sur des formes d'un seul tenant :

| Seuil de liaison | Sphère | Ellipsoïde aplati | Ellipsoïde allongé |
|---|---|---|---|
| 2,5 (celui du projet) | 4,65 morceaux (1 seul morceau : 3/40) | 6,32 (0/40) | 7,70 (0/40) |
| 3 | 1,00 (40/40) | 1,55 (25/40) | 1,70 (22/40) |
| 4 | 1,00 (40/40) | 1,00 (40/40) | 1,00 (40/40) |

Un nuage tiré au hasard sur une surface a des trous plus grands que 2,5 fois l'espacement médian : le graphe de liaison se fragmente de lui-même. Avec un seuil de 4, deux sphères séparées de 0,4 rayon comptent bien pour 2, et celles qui sont plus proches se fondent. Le seuil de 4 garde donc un sens : il voit les vraies séparations à partir d'environ 4 espacements.

**3. Les têtes, remesurées avec un seuil de 4** (mêmes nuages, même sous-échantillonnage de 1 024 points) :

| Têtes | Seuil de 2,5 | Seuil de 4 | D'un seul morceau (seuil de 4) |
|---|---|---|---|
| Parents | 5,67 | 1,08 | 22/24 |
| Fusion directe (v22) | 5,08 | 1,20 | 51/60 |
| Passe visage sur le champ (v22) | 5,13 | 1,20 | 51/60 |
| Collage, bande 0 (v21) | 5,58 | 1,13 | 52/60 |
| Collage, bande 0,03 (v21) | 5,70 | 1,10 | 54/60 |

Par poids, la fusion directe et la passe sur le champ ne dépassent pas 1,42 morceau (à 50/50). La seule différence nette entre méthodes est à 50/50 : 1,42 pour la fusion directe, contre 1,08 et 1,00 pour le collage.

**Ce qui tombe :**
- **La faiblesse 3 du §32 n'existe pas sous cette forme.** Les surfaces des champs ne sont pas grumeleuses : 22 têtes de parents sur 24 sont d'un seul morceau. La piste 2 (filtrer des îles) devient sans objet. L'épaisseur un peu faible (§23) reste, elle, une vraie mesure.
- **Les verdicts de raccord des §27 à §31 reposaient sur `pieces` et `neck_pieces` avec le seuil de 2,5.** Ils mesuraient surtout le hasard du tirage. En particulier :
  - le rejet du collage au §28 (« le raccord ne tient pas ») ;
  - l'explication du §29 (« le nuage du parent est grumeleux ») ;
  - le gain de raccord de la passe sur le champ au §30.
  Le collage, remesuré, est au moins aussi d'un seul tenant que la fusion directe. Les nuages entiers des enfants n'ont pas été enregistrés : `neck_pieces` ne peut pas être recalculé sans un nouveau passage.
- **Les mesures de morceaux des autres rapports** (fusion des têtes, notamment le §9) utilisent la même fonction et sont touchées de la même façon. Leurs comparaisons entre méthodes n'ont de valeur que si l'écart dépasse largement ce bruit.

**Ce qui tient :** toutes les distances de Chamfer, les parts de tête perçues, la corrélation poids / part, les reconnaissances, et le diagnostic du §31. Aucune de ces mesures n'utilise `pieces`. La passe visage sur le champ rend toujours la tête 1,5 fois plus proche du parent dominant à 80/20 et 50/50.

**Correction faite** (2026-12-14, à la demande de l'utilisateur) : `LINK` passe de 2,5 à 4 dans `pipeline/head_measure.py`. Un test vérifie que des tirages aléatoires sur une sphère et sur deux ellipsoïdes restent d'un seul morceau, et que deux sphères écartées de 0,4 rayon en font bien deux. La suite complète passe : 518 tests réussis, 2 ignorés. Toutes les mesures de morceaux (`pieces`, `neck_pieces`, `one_piece`, `mean_pieces`) calculées à partir de maintenant se lisent avec ce seuil. Celles des §1 à §31 de ce rapport, et celles du rapport sur la fusion des têtes, restent au seuil de 2,5 : elles ne se comparent pas aux nouvelles.

**Conséquence pour la passe visage :** le collage du §27, écarté pour un raccord qui était un artefact, redevient un candidat. Il faut cependant le remesurer avec des critères qui ne reposent ni sur `pieces` au seuil de 2,5, ni sur une distance de Chamfer à son propre nuage source (§29, point 3).

## 34. Détachement des os de tête de l'autre parent (2026-12-14, sur CPU, rien n'est encore envoyé)

**La correction** (§31, commit c6db026) : `pipeline/face_pass.detach_other_head` retire leur os aux articulations de la zone de tête que le parent dominant n'a pas (leur parent devient −1). Aucune requête ne les prend plus pour os le plus proche, ni dans la passe visage, ni dans la fusion directe qu'elle complète. La tête est alors celle du seul parent dominant, au lieu de sa tête ajoutée aux têtes réduites des autres. `head_plates.py --face-field detached` l'applique après `own_head_skeleton`. `--only` restreint la mesure à quelques couples.

**Contrôle sur CPU :** 5 couples à la résolution 128, 16 384 points. Quatre ont un parent à tête d'un seul os (0d5858a8, d3ea521c, bf56efa4, 59c5baa2) et 6c762edf sert de témoin. Les morceaux sont remesurés au nouveau seuil de 4 (§33) sur les têtes enregistrées.

| Poids | Fusion directe | Champ + squelette du parent (§29) | Avec détachement |
|---|---|---|---|
| 100/0 | 0,0156 / 1,0 | 0,0156 / 1,0 | 0,0156 / 1,0 |
| 80/20 | 0,0345 / 1,2 | 0,0447 / 1,2 | 0,0353 / 1,2 |
| 50/50 | 0,0765 / 1,0 | 0,0611 / 1,0 | 0,0267 / 1,0 |
| 20/80 | 0,0932 / 1,0 | 0,0802 / 1,2 | 0,0235 / 1,4 |
| 0/100 | 0,0187 / 1,4 | 0,0187 / 1,4 | 0,0127 / 1,4 |

(Chamfer médiane au parent dominant / morceaux moyens de la tête.)

**Ce que ça montre :**
- **Le détachement règle la faiblesse diagnostiquée au §31.** À 20/80, la tête est 4 fois plus proche du parent dominant qu'en fusion directe (0,0235 contre 0,0932), et à 50/50, 2,9 fois (0,0267 contre 0,0765). Les quatre couples à tête d'un seul os passent d'un rapport de 1,00 à 1,03 à un rapport de 0,17 à 0,30 à 20/80.
- **Il améliore même le poids pur 0/100** (0,0127 contre 0,0187). Dans la fusion directe, les os de tête de l'autre parent restent dans le squelette de l'enfant à ce poids. Ils y captent des requêtes et leur donnent la valeur « hors de la forme », ce qui creuse la tête du parent dominant. Ce défaut touche donc aussi la fusion directe seule, pas seulement la passe visage.
- **Le raccord ne se dégrade pas.** Au nouveau seuil, toutes les têtes ont entre 1,0 et 1,4 morceau, comme la fusion directe.
- **80/20 ne gagne rien en médiane** (0,0353 contre 0,0345), et le témoin 6c762edf y recule (rapport de 1,3). Sur 5 couples, je ne sais pas encore si c'est une limite ou du bruit.

**Noyau Kaggle prévu** (une session, plafond de 150 min) : `head_plates.py --refine 0 --face-field detached --face-pass 0` sur les 14 couples × 5 poids, à la résolution 256. La fusion directe sert de témoin. Le collage (`face pass 0`) est remesuré, puisque son rejet reposait sur l'ancienne mesure (§33). Toutes les mesures de morceaux, y compris `neck_pieces`, sont au nouveau seuil de 4.
- **Durée estimée :** environ 2 h, comme le noyau v22 (une surface de plus que la fusion directe ; le collage ne décode rien).
- **À envoyer :** une nouvelle version du paquet `creature-body-code`, de 25,1 Mo (25 077 570 octets). Elle contient le code suivi par git et les champs de l'essai 15, sans aucune donnée.
- **Critère proposé :**
  - Chamfer au parent dominant au moins 1,5 fois plus faible qu'en fusion directe à 50/50 et 20/80 ;
  - pas de recul à 80/20 (rapport médian ≤ 1,0) ;
  - morceaux de cou (seuil de 4) au plus égaux à ceux de la fusion directe, à 0,1 près.

Rien n'est envoyé sur Kaggle sans l'accord de l'utilisateur.

## 35. Détachement sur Kaggle : le critère est rempli (2026-12-14, noyau v23)

**Le noyau :** `head_plates.py --refine 0 --face-field detached --face-pass 0` sur les 14 couples × 5 poids, à la résolution 256. Il a tourné 1 h 56 de GPU. La fusion directe sert de témoin. Les résultats sont dans `build/kaggle_e12/out/out/detached/heads.json`. Toutes les mesures de morceaux sont au seuil de 4 (§33).

| Poids | Fusion directe | Avec détachement | Rapport médian | Couples améliorés | Collage (`face pass child 0`) |
|---|---|---|---|---|---|
| 100/0 | 0,0141 / 1,00 | 0,0141 / 1,00 | 1,00 | 1/14 | 0,0001 / 1,00 |
| 80/20 | 0,0483 / 1,14 | 0,0191 / 1,07 | 0,39 | 13/14 | 0,0080 / 1,00 |
| 50/50 | 0,0914 / 1,43 | 0,0231 / 1,14 | 0,32 | 14/14 | 0,0172 / 1,36 |
| 20/80 | 0,0824 / 1,29 | 0,0216 / 1,57 | 0,25 | 14/14 | 0,0120 / 1,43 |
| 0/100 | 0,0137 / 1,29 | 0,0107 / 1,29 | 1,00 | 3/14 | 0,0013 / 1,29 |

(Chamfer médiane au parent dominant / morceaux de cou moyens. Le rapport compare chaque enfant détaché au même enfant en fusion directe.)

| Résumé sur les 70 enfants | Fusion directe | Avec détachement | Collage |
|---|---|---|---|
| Morceaux de cou moyens | 1,23 | 1,21 | 1,21 |
| Têtes d'un seul morceau | 61/70 | 60/70 | 57/70 |
| Morceaux moyens de la tête | 1,17 | 1,17 | 1,21 |
| Corrélation part de tête / poids | 0,922 | 0,888 | 0,885 |

(Les parents seuls ont 1,07 morceau en moyenne.)

**Le critère du §34 est rempli :**
- À 50/50, la tête est 4,0 fois plus proche du parent dominant (0,0231 contre 0,0914). À 20/80, elle l'est 3,8 fois (0,0216 contre 0,0824). Le seuil était de 1,5.
- À 80/20, le rapport médian est de 0,39, et 13 couples sur 14 s'améliorent. Le recul vu sur CPU au §34 (5 couples, résolution 128) était donc du bruit.
- Les morceaux de cou moyens sont de 1,21 contre 1,23, donc pas de recul.

**Ce que ça montre :**
- **La tête suit enfin le parent dominant à tous les poids mixtes.** Les têtes de chimère n'étaient pas floues faute de capacité du modèle : l'union gardait les os de tête de l'autre parent (§31). Une fois ces os détachés, les têtes mixtes sont à peu près aussi proches de leur parent que celles des poids purs en fusion directe (0,019 à 0,023 contre 0,014).
- **À 0/100, le gain est plus faible qu'au §34** (0,0107 contre 0,0137, 3 couples sur 14 améliorés). Le creusement de la tête par les os de l'autre parent ne touche donc que quelques couples à poids pur.
- **Point faible : le cou à 20/80** (1,57 morceau contre 1,29). Trois enfants en sont la cause : e969eddb × 8d965d3b passe de 2 à 4 morceaux de cou, et les deux enfants de a7752c05 (8fd5b28b, 3b80b35d) passent de 1 à 2, avec une tête en 2 morceaux. Au §34, le détachement donnait déjà 1,4 morceau à ce poids sur CPU. C'est le seul poids où le raccord recule. La moyenne reste bonne parce que 50/50 gagne autant (1,43 vers 1,14).
- **La baisse de corrélation entre part de tête et poids (0,922 vers 0,888) est voulue.** La tête n'est plus mélangée au prorata des poids, elle vient du parent dominant.
- **Le collage, remesuré au nouveau seuil, n'est plus rejeté :** 1,21 morceau de cou, comme le détachement. Il reste plus proche du parent dominant, mais par construction, puisqu'il recopie ses points. Il produit un nuage de points et non un champ, donc il ne remplace pas le détachement dans la chaîne qui extrait les surfaces.

**Conclusion :** le blocage des têtes nettes chez les chimères est levé par le détachement des os de tête de l'autre parent, sans entraînement ni nouvelle donnée. Il reste deux choses à faire : en faire le comportement par défaut de la fusion, et regarder le raccord du cou des trois enfants à 20/80.

## 36. Le détachement devient le comportement par défaut de la fusion (2026-12-15, sur CPU)

**Ce qui change :**
- `pipeline/face_pass.chimera_field(logit_fns, child, union, skeletons)` fait toute la fusion en un appel. Elle donne la fonction de logit de la chimère et l'enfant sur le squelette duquel extraire la surface. Par défaut, la tête est celle du seul parent dominant : squelette de ce parent, os de tête qu'il n'a pas détachés, passe visage sur le champ (§35). `sharp_head=False` rend la fusion directe d'avant, et un enfant sans tête ou dont la tête est la racine garde aussi la fusion directe.
- `dominant_parent` passe de `scripts/head_plates.py` à `pipeline/face_pass.py`. `head_plates` l'importe toujours sous le même nom.
- `scripts/field_blend_plates.py`, la planche de référence de la fusion des champs, l'utilise par défaut. `--plain-blend` rend l'ancien comportement.
- `scripts/head_plates.py` ne change pas : sa méthode « direct » reste le témoin sans détachement.

**Contrôle :** un test vérifie que `chimera_field` sans tête nette rend exactement la fusion directe, et qu'avec tête nette elle rend exactement la composition mesurée sur Kaggle au §35. La suite complète passe (519 tests, 2 ignorés). Rien n'a été relancé sur Kaggle.

**Reste ouvert :** le raccord du cou à 20/80 sur trois enfants (§35).

## 37. Le cou à 20/80 : pas de déchirure due au détachement (2026-12-15, sur CPU)

**La question :** au §35, le détachement fait passer les morceaux de cou de 1,29 à 1,57 à 20/80, à cause de trois enfants. `scripts/neck_lumps.py` (nouveau) découpe la tête et sa bande de cou en morceaux. Pour chaque morceau, il donne sa part des points, son écart au morceau principal en espacements, et les os de l'enfant les plus proches. La bande de cou est mesurée sur deux squelettes : celui de l'enfant, et celui sur lequel la surface est extraite. On sépare ainsi un effet de la mesure d'une vraie déchirure.

**Les deux enfants de a7752c05 (8fd5b28b, 3b80b35d) :** la tête de a7752c05 seul est déjà en deux morceaux (78 % / 22 %, écart de 9 espacements, têtes enregistrées par le noyau v23). L'enfant à 20/80 reproduit cette tête, et le collage donne la même chose. La fusion directe la soudait en un seul morceau parce qu'elle la brouillait. Ce n'est pas un défaut de raccord.

**e969eddb × 8d965d3b**, résolution 256 sur CPU, encodeur sans affinage comme sur Kaggle :

| Poids | Fusion directe | Avec détachement |
|---|---|---|
| 80/20 | 2 : tête ; cou sur l'os 9 (3 %, écart 19) | 2 : tête ; cou sur l'os 9 (6 %, écart 7) |
| 50/50 | 2 : tête ; bout d'os de tête 90-91 (3 %, écart 7) | 1 |
| 20/80 | 2 : tête ; cou sur l'os 9 (16 %, écart 6,7) | 3 : tête ; cou sur l'os 9 (15 %, écart 6,7) ; os de tête 13-15 (5 %, écart 4,4) |

(Morceaux de la tête avec sa bande de cou. Le CPU en compte 3 là où le noyau v23 en comptait 4. Les deux squelettes de mesure donnent les mêmes morceaux à 0,02 près.)

- **Pour ce couple, le détachement ne retire aucun os.** Le parent dominant, 8d965d3b, a toutes les articulations de la zone de tête. L'écart vient seulement de son squelette de tête et de la lecture de son champ seul.
- **Le morceau de cou sur l'os 9 existe déjà en fusion directe,** à tous les poids. L'os 9, celui auquel la tête est attachée, est une articulation porteuse pour 8d965d3b : ce parent n'a pas d'articulation à cet endroit. Cette déchirure entre la tête et le cou est un défaut de la fusion elle-même, antérieur au détachement.
- **Le seul morceau ajouté est un appendice fin de la tête du parent** (os 13 à 15, 5 % des points). Dans 8d965d3b seul, deux appendices de 5 et 6 % tiennent déjà à 3,3 espacements du reste. Dans la chimère, l'un d'eux s'écarte à 4,4 espacements, juste au-delà du seuil de 4. C'est un détail mince de la tête du parent, compté à la limite du seuil, et non une tête détachée du cou.

**Conclusion :** la hausse des morceaux de cou à 20/80 ne vient pas d'une déchirure causée par le détachement. Elle vient de têtes de parents déjà en plusieurs morceaux ou presque, et d'une déchirure du cou à l'os porteur que la fusion directe avait déjà. Le détachement reste le comportement par défaut (§36). La seule vraie piste est le cou à l'os de rattachement, quand le parent dominant n'y a pas d'articulation. Elle concerne la fusion en général, pas la tête.

## 38. La « déchirure du cou » à l'os de rattachement était un effet du masque de mesure (2026-12-15, sur CPU)

**La question du §37 :** le morceau de cou sur l'os 9 de e969eddb × 8d965d3b est-il une vraie déchirure de la fusion ? Le noyau v23 compte 2 morceaux de cou même au poids pur 0/100. Pourtant, le même parent 8d965d3b, fusionné avec fa41b2d8, n'en compte qu'un seul. Même chose pour 99d60a4b : 2 morceaux avec 0d5858a8, 1 avec bf56efa4.

**Contrôle 1, poids pur.** Surfaces tirées du champ, résolution 256, encodeur sans affinage.
- La surface de l'enfant à 0/100 est exactement celle de 8d965d3b : aucun point du parent n'est à plus de 0,02 de l'enfant, dans les deux unions.
- Sous le masque de cou de l'union avec e969eddb, la surface de 8d965d3b seul se coupe pourtant en 3 morceaux (94 %, et deux bouts de 3 % à 20 espacements, sur les os 2, 22, 23 et 36). Sous le masque de l'union avec fa41b2d8, elle reste en 1 morceau.
- Le compte dépend donc du squelette d'union qui définit le masque, et non de la surface : la bande de cou de 0,05 attrape des bouts du corps proches de la tête.

**Contrôle 2, poids mixtes.** On tire les points de la bande étroite (0,05), puis on les relie à travers la surface d'une bande plus large (0,15), avec le même lien de 4 espacements.

| Poids | Méthode | Morceaux, bande étroite | Composantes, à travers la bande large |
|---|---|---|---|
| 80/20 | directe | 2 | 1 |
| 80/20 | détachement | 2 | 1 |
| 20/80 | directe | 2 | 1 |
| 20/80 | détachement | 3 | 1 |
| 0/100 | directe | 2 | 2 |
| 0/100 | détachement | 2 | 2 |

- **Aux poids mixtes, tous les morceaux de cou se rejoignent par la surface juste en dehors de la bande.** La bande étroite tranche le cou en lamelles, et la surface elle-même n'est pas déchirée. Cela vaut aussi pour l'appendice de la tête compté au §37.
- **À 0/100, les 2 composantes restent séparées dans la bande large,** mais la surface est celle du parent seul (contrôle 1). Le deuxième morceau est un bout du corps du parent que le masque attrape.

**Conclusion :** il n'y a pas de déchirure du cou à l'os de rattachement dans ce couple, ni en fusion directe ni avec le détachement. Le §37 l'attribuait à tort à la fusion. La mesure `neck_pieces` (§26, seuil revu au §33) compte trop :
- elle découpe en morceaux une bande étroite dont les morceaux se rejoignent juste à côté ;
- son masque attrape des bouts du corps qui dépendent du squelette d'union.

Elle ne peut pas trancher sur le raccord. Une mesure plus juste compterait les morceaux de la bande étroite selon leur liaison à travers une bande plus large, en écartant ce qui n'est relié qu'au corps.

## 39. Nouvel état de l'art : où le modèle mériterait d'être amélioré maintenant (2026-12-15)

**Pourquoi le refaire :** depuis le §32, deux de ses pistes sont faites.
- **Piste 1, finir la passe visage :** elle est faite. Avec le détachement des os de tête de l'autre parent, la tête de chimère est 3,8 à 4 fois plus proche du parent dominant aux poids mixtes (§35). C'est désormais le comportement par défaut de la fusion (§36).
- **Piste 2, mesurer les « îles » des surfaces :** elle est faite, et a montré que les grumeaux venaient de la mesure (§33). Les morceaux de cou aussi étaient un artefact (§37, §38).

Le paysage a donc changé : les têtes de chimère sont nettes, et les faiblesses qui restent sont d'un autre ordre.

**Méthode :** comme au §32, articles lus à travers leurs résumés et pages de projet, sans en reprendre les chiffres. Rien n'est lancé.

### 39.1 Ce qui confirme les choix du projet

- **Muses** (Lu et al., CVPR 2026) compose des créatures fantastiques sans entraînement. Il conçoit d'abord un squelette, puis assemble les parties dans un espace latent structuré (celui de TRELLIS) guidé par ce squelette, et décode le tout. C'est, à l'échelle d'un générateur du commerce, la démarche de ce projet : le squelette comme base de la composition, et la fusion faite dans les latents des parties. Ses échecs viennent des deux briques extérieures (le générateur 3D et l'outil d'extraction de squelette). Ce projet les maîtrise toutes les deux, puisque ses squelettes sont donnés et ses champs appris par os.
- **AniGen** (avril 2026) et **Rigel3D** (Chatzis, Loizou et Kalogerakis, mai 2026) génèrent ensemble la forme et le squelette, avec des latents couplés de surface et de squelette. Rigel3D note que le détail de surface est à l'extérieur, et le squelette, épars, à l'intérieur. Ils confirment que lier la forme au squelette est la direction du domaine, ce que fait `BoneFieldAE` avec ses champs par os et ses ancres.
- **CharacterMixer** reste, à ma connaissance, la seule référence sur l'interpolation de personnages qui tient compte du squelette. Je n'ai pas trouvé de suite en 2025-2026. Sa limite déclarée (des squelettes très différents) est celle que le §31 a rencontrée sur la tête et que le détachement contourne.

### 39.2 Faiblesse A : la tête de chimère est celle d'un parent, pas un mélange

**Ce qu'on a mesuré :** avec le détachement, la tête suit le parent dominant. La corrélation entre la part de tête et le poids baisse de 0,922 à 0,888 (§35), et c'est voulu. Mais une chimère à 50/50 a la tête de l'un ou de l'autre, jamais une tête intermédiaire.

**Ce que fait la littérature :**
- **Chirpy3D** (2025) apprend un espace latent continu par partie (pour des oiseaux) : on y mélange et recombine les parties de plusieurs espèces, et on peut s'y déplacer de façon continue.
- **SALAD** et **SPAGHETTI** (§32) mélangent des parties puis rendent la forme cohérente par une passe de raffinement.
- **Muses** compose dans l'espace latent structuré, guidé par le squelette.

**Ce que ça suggère :** si le projet veut des têtes intermédiaires, la voie est un mélange dans les latents d'ancre de la tête, suivi d'un raffinement, et non dans les champs : la moyenne des champs donne les têtes floues des §26 à §31. C'est une nouvelle méthode de fusion des têtes. La règle de l'utilisateur (§10 du rapport de fusion) l'interdisait tant qu'aucun modèle ne dessinait de têtes nettes. Les chimères en dessinent désormais (§35), mais la décision revient à l'utilisateur. Si une tête d'un seul parent suffit, il n'y a rien à faire.

### 39.3 Faiblesse B : on ne sait pas encore si les têtes de chimère sont reconnaissables

**Ce qu'on a mesuré :** une Chamfer au parent dominant (§35) et des morceaux (§33, §38). La reconnaissance au plus proche voisin parmi les vraies têtes, qui jugeait les générateurs (§11 à §23, 87 % pour l'encodeur), n'a jamais été appliquée aux chimères.

**Ce que fait la littérature :** les travaux de composition (Muses, DreamBeast, Chirpy3D) jugent la fidélité de chaque partie à sa source, pas seulement la géométrie d'ensemble.

**Ce que ça suggère :** appliquer aux têtes du noyau v23 (déjà enregistrées dans `heads_heads.npz`) la reconnaissance au plus proche voisin. Une tête de chimère à 80/20 ou 20/80 devrait être reconnue comme celle du parent dominant. Sans entraînement, sur CPU.

### 39.4 Faiblesse C : le générateur de latents ne tire que des têtes plausibles (inchangée depuis le §32.2)

Rien de neuf ne la change. Les pistes du §32.2 restent valables : récupérer une tête dans la bibliothèque puis l'encoder (sans entraînement), ou une cascade positions puis latents, comme SALAD, TRELLIS et, en 2026, les générateurs en deux étapes comme Rigel3D. Elle ne concerne que les créatures générées, pas les chimères de deux parents réels.

### 39.5 Faiblesse D : la correspondance entre squelettes est une règle sur l'union

**Ce qu'on a mesuré :** la zone de tête et le masque du cou dépendent du squelette d'union. Le même parent à poids pur se mesurait différemment selon l'autre parent (§38).

**Ce que fait la littérature :**
- **PALUM** (janvier 2026, reciblage de mouvement) classe les écarts de topologie entre squelettes en trois cas : isomorphe, homéomorphe, non homéomorphe. Il traite chacun par attention croisée.
- **Motion2Motion** (2025) transfère entre topologies différentes, même entre espèces, à partir de quelques correspondances d'articulations, données à la main ou trouvées automatiquement.

**Ce que ça suggère :** classer chaque couple selon ces trois cas, sur la tête et le cou, et regarder si les couples non homéomorphes sont ceux où la fusion se comporte mal. C'est une mesure sur CPU, sans entraînement. Elle dirait si une correspondance apprise ou fixée à la main vaut d'être faite.

### 39.6 Faiblesse E : les parties minces (inchangée depuis le §32.4)

Les têtes encodées restent un peu minces (§23). Les travaux récents sur l'échantillonnage (un échantillonneur guidé par une probabilité, 2025, ou guidé par une TSDF) vont dans le sens du §32 : tirer plus de requêtes près des surfaces fines. Cela demande un nouvel entraînement des champs, et rien dans les mesures des chimères n'en fait une priorité.

### 39.7 Classement (avis du rédacteur)

| Rang | Piste | Faiblesse | Coût | Entraînement |
|---|---|---|---|---|
| 1 | Finir la mesure du cou (en cours) et remesurer les chimères | Mesures | CPU, puis une remesure sur Kaggle si le nombre de couples l'exige | Non |
| 2 | Reconnaissance des têtes de chimère du noyau v23 | B | CPU | Non |
| 3 | Classer les couples par topologie de tête et de cou (isomorphe, homéomorphe, non homéomorphe) | D | CPU | Non |
| 4 | Tête retrouvée dans la bibliothèque puis encodée, pour les créatures générées | C | CPU, puis environ 1 h de Kaggle | Non |
| 5 | Mélange des latents d'ancre de tête, puis raffinement | A | 3 à 7 h de Kaggle | Oui, et décision de l'utilisateur |
| 6 | Cascade positions → latents pour le générateur de tête | C | 3 à 7 h de Kaggle | Oui |
| 7 | Échantillonnage renforcé près des surfaces fines | E | Un nouvel entraînement des champs | Oui |

**Mon avis :** les têtes de chimère sont nettes, et la fusion n'a plus de défaut mesuré. Les trois premières pistes servent à le vérifier sous d'autres angles, sur CPU. Le prochain vrai choix revient à l'utilisateur. Soit le projet veut des têtes intermédiaires dans les chimères (piste 5), et il faut lever la règle du §10. Soit il veut des têtes nouvelles pour des créatures générées (pistes 4 et 6). Les deux sont des chantiers de modèle, les autres non.

### Sources du §39

- [Muses: Designing, Composing, Generating Nonexistent Fantasy 3D Creatures without Training (arXiv 2601.03256, CVPR 2026)](https://arxiv.org/abs/2601.03256)
- [AniGen: Unified S³ Fields for Animatable 3D Asset Generation (arXiv 2604.08746)](https://arxiv.org/abs/2604.08746)
- [Rigel3D: Rig-aware Latents for Animation-Ready 3D Asset Generation (arXiv 2605.13129)](https://arxiv.org/abs/2605.13129)
- [CharacterMixer: Rig-Aware Interpolation of 3D Characters (arXiv 2402.15580)](https://arxiv.org/abs/2402.15580)
- [Chirpy3D: Continuous Part Latents for Creative 3D Bird Generation (arXiv 2501.04144)](https://arxiv.org/abs/2501.04144)
- [DreamBeast: Distilling 3D Fantastical Animals with Part-Aware Knowledge Transfer (arXiv 2409.08271)](https://arxiv.org/abs/2409.08271)
- [SALAD: Part-Level Latent Diffusion (arXiv 2303.12236)](https://arxiv.org/abs/2303.12236)
- [PALUM: Part-based Attention Learning for Unified Motion Retargeting (arXiv 2601.07272)](https://arxiv.org/abs/2601.07272)
- [Motion2Motion: Cross-topology Motion Transfer with Sparse Correspondence (arXiv 2508.13139)](https://arxiv.org/abs/2508.13139)
- [Probability-guided Sampler for neural implicit surfaces (arXiv 2506.08619)](https://arxiv.org/abs/2506.08619)
- [TSDF-Sampling (arXiv 2311.17878)](https://arxiv.org/abs/2311.17878)

## 40. Une mesure du cou corrigée (2026-12-16, sur CPU)

**Ce qui change :** `neck_pieces` (`scripts/head_plates.py`) suit la conclusion du §38.
- **Le cou est l'os de rattachement seul.** On compte les points des os de tête, plus ceux de l'os dont la tête dépend, à moins de 0,15 de la tête. Les points d'autres os proches de la tête (une mâchoire contre une patte) sont le corps, pas le cou : l'ancienne bande les attrapait selon le squelette d'union.
- **Deux morceaux n'en font qu'un si la surface les relie près de la tête.** Le lien (4 espacements médians) se fait à travers tous les points à moins de 0,15 de la tête, quels que soient leurs os, et non plus dans une bande étroite de 0,05 qui tranchait le cou en lamelles.
- Le seuil d'un morceau (2 % des points comptés) ne change pas.

**Tests :** deux nouveaux tests sur un cylindre en guise de cou. Une tête coupée de son cou compte 2 morceaux, une tête entière 1. Une boule d'un autre os posée près de la tête ne compte pas.

**Remesure sur 4 couples,** surfaces tirées du champ à la résolution 256, encodeur sans affinage. Ce sont les couples où l'ancienne mesure comptait trop (e969eddb × 8d965d3b, 0d5858a8 × 99d60a4b) et leurs témoins (bf56efa4 × 99d60a4b, cf18d3a5 × 054774fa). Cela fait 40 cas, à environ 10 minutes par cas sur CPU. Le tableau donne le nombre de morceaux, ancienne mesure → nouvelle.

| Couple | Méthode | 100/0 | 80/20 | 50/50 | 20/80 | 0/100 |
|---|---|---|---|---|---|---|
| e969eddb × 8d965d3b | directe | 1 → 1 | 2 → 1 | 2 → 1 | 2 → 1 | 2 → 1 |
| e969eddb × 8d965d3b | détachement | 1 → 1 | 2 → 1 | 1 → 1 | 3 → 1 | 2 → 1 |
| 0d5858a8 × 99d60a4b | directe | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 2 → 1 |
| 0d5858a8 × 99d60a4b | détachement | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 2 → 1 |
| bf56efa4 × 99d60a4b | les deux | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |
| cf18d3a5 × 054774fa | les deux | 1 → 1 | 1 → 1 | **3 → 3** | 1 → 1 | 1 → 1 |

- **Les 9 cas où l'ancienne mesure comptait trop tombent à 1 morceau.** Cela vaut aussi aux poids purs 0/100 des deux couples du §38, où la surface est celle du parent seul. Les morceaux en trop étaient des bouts de corps attrapés par le masque, et la nouvelle mesure les écarte.
- **Sur les cas propres, les deux mesures sont d'accord.** C'est le cas des 10 cas du témoin bf56efa4 et de 8 cas sur 10 de cf18d3a5.
- **cf18d3a5 × 054774fa à 50/50 compte 3 morceaux avec les deux mesures, et c'est un vrai défaut, mais de la tête et non du cou.**
  - Le noyau v23 comptait déjà 3 morceaux pour la tête seule, sans le cou, pour les trois méthodes. Les deux parents ont pourtant une tête en un seul morceau.
  - Le corps principal fait 94 % des points.
  - Les deux autres morceaux, de 4 % et 2 %, sont sur des os de tête à 4 à 8 espacements du corps principal, à peine au-delà du lien de 4 espacements. Le premier est sur les os 54 et 56, des os d'annexe de cf18d3a5 qui n'ont pas de nom dans son squelette. Le second est surtout sur l'os 67.
  - Avec le détachement, la tête reprend la plus grande part de cf18d3a5, mais seulement à 76 % à 50/50, contre 85 % à 80/20. Ces fines annexes s'amincissent jusqu'à se détacher.
  - C'est le seul échec de reconnaissance du détachement à 50/50 (§41). C'est la faiblesse E, des parties minces (§39.6), au poids où le parent dominant n'est choisi que par l'ordre.

**Ce qui reste :** remesurer les 70 enfants du noyau v23 avec la nouvelle mesure, ce qui demande une passe sur Kaggle et l'accord de l'utilisateur. À 50/50, le détachement ne prend pas toute la tête du parent dominant (76 % ici). Si on veut une tête entière à ce poids, c'est une question de la passe visage, et non de la mesure.

## 41. Les têtes de chimère sont reconnues comme celles du parent dominant (2026-12-16, sur CPU)

**La question (piste 2 du §39.7) :** au-delà de la Chamfer du §35, une tête de chimère est-elle reconnaissable ? Le critère est celui des §11 à §23 : la tête la plus proche, au sens de la Chamfer symétrique, doit être celle de la bonne créature. Ici, la bonne créature est le parent dominant.

**Méthode :** `scripts/chimera_head_recognition.py`, sans entraînement.
- Les têtes viennent du noyau v23 (`build/kaggle_e12/out/out/detached/heads_heads.npz`). Chaque tête est centrée et réduite à 1 024 points.
- **Bibliothèque :** les 20 têtes de parents du noyau, plus les 60 têtes réelles d'entraînement (`train_heads_8192.npz`, §11) comme leurres. Cela fait 80 têtes, soit un hasard à environ 1 %. Une tête de parent présent dans plusieurs couples est prise dans le dernier couple où il apparaît.
- **Couples :** 12 sur 14. Le noyau enregistre les têtes sous les 8 premiers caractères du premier parent. Les couples 8fd5b28b × 149af3d8 et 6e6920f4 × 2957e37e ont donc été écrasés par un autre couple au même premier parent. Il faudra une clé par couple dans `head_plates.py` si on refait ce noyau.
- **Parent dominant :** celui qui a le poids le plus fort, le premier à 50/50, comme `dominant_parent`.

**Résultat (part des têtes reconnues comme celle du parent dominant, 12 enfants par case) :**

| Méthode | 100/0 | 80/20 | 50/50 | 20/80 | 0/100 | Poids mélangés |
|---|---|---|---|---|---|---|
| Fusion directe | 100 % | 100 % | 75 % | 75 % | 100 % | 83 % |
| **Détachement (par défaut, §36)** | 100 % | 100 % | 92 % | 92 % | 100 % | **94 %** |
| Collage de la tête | 92 % | 100 % | 92 % | 83 % | 100 % | 92 % |

- **Le détachement rend une tête reconnaissable dans 94 % des cas aux poids mélangés,** contre 83 % pour la fusion directe. C'est au niveau de l'encodeur sur des créatures jamais vues (87 %, §23), alors que la bibliothèque contient 80 têtes.
- **Les deux échecs du détachement sont au rang 2 :**
  - cf18d3a5 à 50/50, au seuil exact où le parent dominant n'est fixé que par l'ordre ;
  - 3b80b35d à 20/80, dont le parent a7752c05 a déjà une tête en deux morceaux (§37).
- **Les échecs de la fusion directe sont loin :** le parent dominant arrive au rang 4 à 15. Une seule fois, la tête ressemble davantage à l'autre parent. Les autres fois, elle ressemble à une tête étrangère : c'est la tête floue des §26 à §31.
- Sans les 60 leurres, avec les seules 20 têtes de parents, les chiffres sont identiques : aucune erreur ne vient des leurres.

**Conclusion :** la faiblesse B du §39.3 est levée pour les chimères à deux parents réels. Leurs têtes nettes sont aussi des têtes reconnaissables, celle du parent dominant. Il reste la faiblesse A (une tête intermédiaire, décision de l'utilisateur) et la faiblesse C (les créatures générées). Le classement du §39.7 avance d'un rang : la prochaine piste sur CPU est la 3, classer les couples par topologie de tête et de cou.

## 42. La topologie de la tête et du cou ne prédit pas la qualité de la fusion (2026-12-16, sur CPU)

**La question (piste 3 du §39.7) :** comme PALUM, on classe chaque couple selon l'écart entre les squelettes de tête et de cou de ses deux parents.
- **Isomorphe :** même arbre.
- **Homéomorphe :** même arbre une fois fusionnées les chaînes d'os à un seul enfant (un cou plus long, un museau en plus d'os).
- **Non homéomorphe :** une branche de plus ou de moins (cornes, oreilles, mâchoire).

On regarde ensuite si les couples non homéomorphes sont ceux où la fusion se comporte mal.

**Méthode :** `scripts/head_topology.py`, sur les squelettes des 14 couples du noyau v23.
- L'arbre de tête et de cou d'un parent part de la tête propre du parent (`own_head_top`), sous-arbre compris. On y ajoute la chaîne d'os à un seul enfant au-dessus, jusqu'au premier os qui porte autre chose (les épaules).
- On fait deux passes : avec les os d'annexe (appendices), puis sans eux (`--no-annex`).

On croise avec la Chamfer au parent dominant du noyau v23, moyennée sur 80/20, 50/50 et 20/80, et avec la reconnaissance du §41.

**Résultat :**
- **Avec les annexes, les 14 couples sont non homéomorphes.** Les têtes vont de 1 à 45 os, et aucun couple n'a deux arbres de même forme.
- **Sans les annexes,** il y a 2 couples isomorphes (8fd5b28b × 149af3d8, 59c5baa2 × 4d4e06ae), 2 homéomorphes (les deux enfants de a7752c05) et 10 non homéomorphes.

| Classe (sans annexes) | Couples | Chamfer, détachement | Chamfer, fusion directe |
|---|---|---|---|
| Isomorphe | 2 | 0,025 et 0,032 | 0,085 et 0,092 |
| Homéomorphe | 2 | 0,022 et 0,020 | 0,110 et 0,077 |
| Non homéomorphe | 10 | de 0,010 à 0,064, médiane 0,030 | de 0,035 à 0,274 |

- **La classe ne sépare pas les couples.** Les couples de même forme ne fusionnent ni mieux ni moins bien que les autres, avec ou sans détachement.
- **Un écart continu ne fait pas mieux.** On a essayé l'écart du nombre d'os de tête entre les parents (valeur absolue du logarithme de leur rapport). Sa corrélation de rang avec la Chamfer est de -0,09 à -0,19 (p > 0,5), dans les deux passes et pour les deux méthodes.
- **Les échecs de reconnaissance du §41 sont dans les deux classes.** cf18d3a5 est non homéomorphe, 3b80b35d est homéomorphe sans annexes.
- **Limites :** 14 couples, un seul noyau. Les deux couples écrasés dans les têtes enregistrées (§41) ont leur Chamfer, mais pas leur propre reconnaissance.

**Pourquoi :** le détachement prend la tête d'un seul parent (§34 à §36). Il n'a donc pas à faire correspondre les os de tête des deux parents. L'écart de topologie, qui gêne un reciblage os par os comme celui de PALUM, ne gêne pas cette fusion. La fusion directe, qui mélange les têtes, est mauvaise dans toutes les classes.

**Conclusion :** une correspondance de squelettes apprise ou faite à la main ne vaut pas d'être faite pour les têtes de chimère. La faiblesse D du §39.5 n'en est pas une pour la tête. Le masque de mesure qui dépendait de l'union (§38) est corrigé au §40. Les trois pistes sur CPU du §39.7 sont faites, sauf la remesure du cou en cours. Les suivantes sont des chantiers de modèle (pistes 4 à 7), et le choix entre une tête intermédiaire (piste 5) et des têtes pour les créatures générées (pistes 4 et 6) revient à l'utilisateur.

## 43. Remesure sur Kaggle des 70 enfants avec la mesure du cou du §40 (2026-12-16, noyau v24)

**Le noyau :** même commande que le noyau v23 (§35), avec le code de 7e6a820. Il contient la mesure du cou du §40 et une clé de tête par couple, ce qui garde les 14 couples dans `heads_heads.npz` (§41). Le paquet faisait 25 085 371 octets, et la taille a été vérifiée en ligne. Le noyau a tourné environ 2 h de GPU. Les résultats sont dans `build/kaggle_e13/out/out/detached/`.

**Reproductibilité :** les Chamfer aux parents sont identiques à celles du noyau v23 à 10⁻⁴ près, pour les 210 têtes. Seule la mesure du cou a changé.

**Morceaux de cou, moyenne sur les 14 enfants, ancienne mesure (v23) → nouvelle (v24) :**

| Méthode | 100/0 | 80/20 | 50/50 | 20/80 | 0/100 |
|---|---|---|---|---|---|
| Fusion directe | 1,00 → 1,00 | 1,14 → 1,00 | 1,43 → 1,14 | 1,29 → 1,07 | 1,29 → 1,29 |
| **Détachement** | 1,00 → 1,00 | 1,07 → 1,00 | 1,14 → 1,14 | 1,57 → 1,21 | 1,29 → 1,14 |
| Collage | 1,00 → 1,00 | 1,00 → 1,07 | 1,36 → 1,29 | 1,43 → 1,21 | 1,29 → 1,14 |

Il reste 21 cas sur 210 à plus d'un morceau. Ils se rangent en trois groupes :
- **18 cas où le cou ne compte pas plus de morceaux que la tête seule.** Le morceau en trop est dans la tête, pas au raccord. Ce sont :
  - les enfants de a7752c05 (10 cas), dont le parent a déjà une tête en deux morceaux (§37) ;
  - cf18d3a5 × 054774fa à 50/50 (3 cas), avec ses fines annexes (§40) ;
  - cinq cas isolés à 2 ou 3 morceaux de tête : d3ea521c, 6c762edf et 6e6920f4 × 7e39271d en collage, 6e6920f4 × 7e39271d en fusion directe à 20/80, et bf56efa4 × 99d60a4b en fusion directe à 0/100.
- **2 cas où le cou ajoute un morceau à une tête entière, sur 8fd5b28b × 149af3d8 :** avec le détachement à 20/80, et en fusion directe à 0/100. Ce dernier est un poids pur, où la surface est celle du parent seul : c'est donc encore la mesure, ou le cou propre de 149af3d8, et non la fusion.
- **1 cas en collage, 59c5baa2 × 4d4e06ae à 80/20.** Le collage n'est pas la méthode par défaut.

**Différence entre CPU et GPU :** bf56efa4 × 99d60a4b en fusion directe à 0/100 donne 1 morceau sur CPU (§40), mais 2 morceaux de tête et 2 de cou sur Kaggle. La surface extraite à la résolution 256 n'est pas tout à fait la même sur les deux machines. Un morceau fin juste au-delà du lien de 4 espacements peut donc basculer d'un côté ou de l'autre.

**Reconnaissance des têtes (§41) sur les 14 couples, aux poids mélangés :**

| Méthode | Reconnues |
|---|---|
| Fusion directe | 34/42 (81 %) |
| **Détachement** | **39/42 (93 %)** |
| Collage | 37/42 (88 %) |

- **Les 12 couples du §41 donnent les mêmes résultats.** Les deux couples retrouvés ajoutent un échec du détachement : 6e6920f4 × 2957e37e à 20/80, au rang 7.
- **Cet échec vient de la mesure.** Au poids pur 0/100, où la surface est celle de 2957e37e, la tête de l'enfant n'est reconnue qu'au rang 4, pour les trois méthodes. La zone de tête de l'enfant (2 703 points) déborde celle que l'union attribue au parent (1 754 points), et la Chamfer au parent vaut 0,05 au lieu de 0,02 environ. La faute est à la zone de tête vue du côté de ce parent, pas à la fusion.

**Conclusion :** avec la nouvelle mesure, le raccord entre la tête et le cou n'a plus de défaut propre à la fusion dans le détachement par défaut. Les morceaux qui restent sont dans la tête :
- une tête de parent déjà en deux morceaux ;
- de fines annexes à 50/50 ;
- des bouts minces qui basculent d'une machine à l'autre.

C'est la faiblesse E (§39.6), des parties minces, qui demanderait un nouvel entraînement des champs. La piste 1 du §39.7 est faite. Les pistes sur CPU sont épuisées. La suite est un chantier de modèle à choisir par l'utilisateur : têtes intermédiaires (piste 5) ou têtes pour les créatures générées (pistes 4 et 6).

## 44. Têtes intermédiaires par mélange des latents d'ancre, sans entraînement (2026-12-17, GPU du PC)

**But (piste 5 du §39.7) :** donner aux chimères une tête qui tienne des deux parents, au lieu de la tête du parent dominant que copie le détachement. La règle du §10 est levée pour cette piste par l'utilisateur.

**Méthode :** le mélange des latents d'ancre de novembre (`pipeline/head_blend`, variante `base`), avec le modèle trial 15. Une étape de nettoyage sans entraînement est ajoutée : la tête mélangée est décodée, puis relue par l'encodeur des champs (`reprojected_logit`) et décodée de nouveau. Options `--anchors --anchor-reencode --weights` de `scripts/head_plates.py` (commit 09dda4a). Calcul sur la RTX 4060 du PC, sans Kaggle : 15 min pour le pilote (2 couples à 50/50), environ 3 h 30 pour les 14 couples à 80/20, 50/50 et 20/80. Résultats dans `build/local_anchors/` (`all.json`, `all_heads.npz`, et `mid_5050.png` pour la vue des 8 couples ci-dessous).

**Résultats sur les 14 couples (42 enfants par méthode) :**

| Méthode | Part du 1er parent 80/20 · 50/50 · 20/80 | Rapport des Chamfer à 50/50 | Tête d'un morceau | Cou moyen |
|---|---|---|---|---|
| Fusion directe | 0,81 · 0,64 · 0,36 | 2,1 | 37/42 | 1,07 |
| Ancres | 0,73 · 0,58 · 0,40 | 1,8 | 37/42 | 1,07 |
| **Ancres relues** | 0,72 · 0,58 · 0,40 | **1,7** | **40/42** | **1,00** |
| Détachement (défaut) | 0,91 · 0,87 · 0,12 | 8,5 | 34/42 | 1,12 |

Le rapport des Chamfer est la plus grande des deux distances aux parents divisée par la plus petite : 1 pour une tête à mi-chemin, grand pour une copie d'un parent.

- **Les ancres relues sont la seule méthode qui donne des têtes intermédiaires sans les casser.** À 50/50, 10 têtes sur 14 sont entre les deux parents (rapport sous 2), contre 7 en fusion directe et 0 avec le détachement. Le cou est d'un seul morceau dans les 42 enfants.
- **La relecture par l'encodeur referme les déchirures sans changer la forme.** Elle fait passer les têtes d'un morceau de 37 à 40 sur 42 et les parts bougent de 0,01 au plus. Les deux têtes encore en deux morceaux sont à 50/50 : e969eddb × 8d965d3b et 6e6920f4 × 7e39271d.
- **Le poids pèse moins sur la tête.** La corrélation entre poids et part du 1er parent tombe à 0,69, contre 0,75 en fusion directe et 0,83 avec le détachement. Les parts restent ramenées vers le milieu (0,72 à 80/20, 0,40 à 20/80).
- **Ce que montrent les têtes à 50/50 :** une seule tête fermée qui reprend des traits des deux parents. Le bloc de fa41b2d8 porte la corne enroulée de 8d965d3b, devenue une bosse ronde. L'oreille pointue de d3ea521c est posée sur le volume arrondi de fdf7dd8a. La pointe fine de 4d4e06ae devient un moignon épais sur 59c5baa2. Le détachement, lui, recopie la tête du parent A dans les 8 couples regardés.
- **Le défaut qui reste est l'effet ballon de novembre.** Les parties minces d'un parent (cornes, pointes, antennes) gonflent en bosses. C'est la faiblesse E (§39.6) : le décodeur des champs ne sait pas garder une partie mince quand le latent sort des têtes vues à l'entraînement. cf18d3a5 × 054774fa reste un amas de lobes, comme aux §40 et §43.

**Conclusion :** les ancres relues par l'encodeur donnent, sans entraînement, des têtes intermédiaires d'un seul tenant, au cou propre, pour 10 couples sur 14 à 50/50. Elles peuvent devenir une option des chimères, le détachement restant le défaut pour qui veut la tête d'un parent. Un raffinement entraîné sur Kaggle ne réglerait pas l'effet ballon, qui vient du décodeur : il faudrait d'abord le nouvel entraînement des champs pour les parties minces (faiblesse E).

## 45. Les têtes intermédiaires deviennent une option des chimères (2026-12-17, GPU du PC)

**L'option :** `scripts/field_blend_plates.py --intermediate-head`. Le code des ancres est passé de `scripts/head_plates.py` à `pipeline/head_blend.py` :
- `intermediate_chimera_field` donne le champ de la chimère : la tête est décodée des ancres mélangées des deux parents (§44), le reste est la fusion directe.
- Pour un trio, ou quand la tête est la racine du squelette, elle garde la tête du parent dominant du §35, qui reste le défaut sans l'option.
- `head_read_back` relit la surface obtenue par l'encodeur des champs, **sur les os de la tête seulement**.

**Pourquoi la tête seulement :** un premier essai sur les 9 recettes de la planche (résolution 128, sans raffinement des codes) relisait tout le corps, comme au §44. À 100/0, cette relecture coupait le corps du renard d3ea521c en deux au milieu du dos, alors que le mélange seul le laissait entier. L'encodeur ne voit qu'un nuage, et sur le squelette de l'enfant il peut ouvrir une déchirure n'importe où. Le §44 ne mesurait que la tête et ne pouvait pas le voir. Relire la tête seule laisse le renard d'un morceau à 100/0 et à 80/20.

**La relecture de la tête seule répare autant :** remesure des 5 couples où la relecture complète avait réparé une tête au §44, à 50/50 et 20/80 (`build/local_anchors/headonly.json`).
- Les 5 têtes réparées le restent, et 6e6920f4 × 7e39271d à 50/50 passe de 2 morceaux à 1.
- Une tête se casse en plus : e969eddb × 8d965d3b à 20/80 passe de 1 à 2 morceaux.
- Les parts bougent de 0,03 au plus, les Chamfer de 0,01 au plus. Le cou reste d'un morceau partout, sauf là où la fusion directe le casse déjà.

`head_plates.py --anchor-reencode` utilise maintenant la même relecture. Sur la planche des chimères avec l'option, les 42 enfants sont non vides et la corrélation entre poids et part perçue est de 0,95. Tests : 529 passent, 2 sont sautés, plus deux nouveaux tests (le corps reste la fusion directe, seule la tête est relue).
