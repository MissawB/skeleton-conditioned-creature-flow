# État de l'art : les dernières limites de l'appariement des squelettes

Date : 2026-11-08. Branche : `feat/bone-fields`, après le commit 8747981 (ré-enracinement, accroche en série, côtés pris à la racine).

**Question.** L'appariement par régions ([`État de l'art appariement des squelettes.md`](État%20de%20l'art%20appariement%20des%20squelettes.md), §6) a réglé l'essentiel des têtes et des pattes en double. Il reste trois limites :

1. les rigs dégénérés, de quelques articulations sur une seule chaîne ;
2. les pattes qu'un même thorax porte depuis un seul point ;
3. la tête mal trouvée quand les os n'ont pas de nom.

Que pèsent-elles vraiment, que propose la littérature pour chacune, et dans quel ordre les traiter ?

**Ce que ce document ne refait pas.** CharacterMixer, Muses, PALUM, Rigel3D et le reciblage entre topologies sont déjà présentés dans le rapport précédent. Ils ne reviennent ici que pour le point précis qui nous manque.

## En bref

1. **La troisième limite était surestimée par notre propre mesure.**
   - Sans les noms, le rapport précédent annonçait 154 têtes appariées sur 302. Ce compte exigeait que la chaîne exacte de la tête soit appariée à celle de l'autre parent.
   - Si on compte plutôt les enfants qui n'ont **qu'une tête** (une paire de chaînes au niveau des deux têtes nommées, ou au-delà), on obtient **230 couples sur 300**.
   - Prise animal par animal, la règle géométrique trouve la bonne tête **321 fois sur 347**. Il reste 26 erreurs, dont 13 sur des créatures mal orientées (tête vers −x, vers le bas ou sur le côté).
2. **Le thorax partagé est la limite qui coûte le plus en pattes doubles.**
   - 23 animaux sur 347 portent au moins quatre pattes sur une seule chaîne du corps.
   - Les couples qui en contiennent un ratent 30 pattes avant ou arrière sur 136 (22 %), contre 37 sur 708 (5 %) pour les autres. Ils font donc presque la moitié des pattes ratées.
   - Seules 2 de ces 30 pattes s'apparient à la mauvaise région. **Les autres restent sans partenaire**, c'est-à-dire qu'elles apparaissent en double dans la chimère : le défaut d'origine.
3. **Les rigs dégénérés sont rares** : 22 animaux sur 347 ont au plus 8 articulations ou au plus 2 chaînes. Ils font pourtant la plupart des 10 têtes encore ratées avec les noms.
   - La cause est structurelle : leur tête est au bout de la chaîne racine. Notre alignement des colonnes travaille chaîne contre chaîne et apparie donc cette chaîne avec le bassin de l'autre parent.
4. **La littérature traite les deux premières limites de la même façon : on ne correspond pas nœud à nœud, on autorise un nœud à correspondre à un segment.**
   - C'est l'opération « merge/splice » de la distance d'édition des graphes de chocs (Sebastian, Klein, Kimia).
   - C'est l'appariement plusieurs-à-plusieurs de Zaslavskiy, Bach et Vert.
   - C'est le dépooling d'os d'Aberman et al.
   - C'est le cas « 1-n » de CharacterMixer.
   - SAMoR (2026) range les membres dans 8 emplacements fonctionnels. Plusieurs pattes partagent un emplacement, sans aucune contrainte d'arbre.
5. **Pour la tête sans noms, aucune règle géométrique simple ne suffit.**
   - J'ai essayé « la chaîne la plus épaisse est la tête », qui ne dépend pas de l'orientation : 260/347, contre 317/347 pour la règle actuelle, et elle ne rattrape que 8 des erreurs.
   - Les estimateurs d'orientation récents échouent justement par des retournements de 180°, c'est-à-dire en confondant la tête et la queue (Scarvelis et al., ICML 2025).
   - Les travaux de 2026 (SAMoR, SATA, Rigel3D) **apprennent l'étiquetage des articulations en se servant des noms comme étiquettes d'entraînement seulement**. Nous avons ces noms sur 67 % des animaux et 90 % des humanoïdes.
6. **Ma recommandation, dans l'ordre :**
   - corriger la mesure ;
   - aligner les colonnes en continu, par position le long du corps, en coupant les chaînes. Cela règle les rigs dégénérés ;
   - accrocher les membres à une position sur le corps de l'enfant, et non plus à un nœud. Cela règle le thorax ;
   - en dernier, apprendre un petit classifieur de régions sur nos rigs nommés, pour les rigs sans noms.

   Je déconseille pour l'instant la canonicalisation d'orientation en amont et le re-riggage automatique : ils sont chers pour un gain de 13 têtes au plus (§4).

## 1. Ce que les limites pèsent vraiment

Toutes les mesures portent sur les animaux du test qui nomment leur tête (347), avec 300 couples tirés au hasard (graine 0, même tirage que §6 du rapport précédent). Scripts : `diag_limits.py`, `diag_hidden.py`, `diag_thorax.py` et `diag_thick.py`, dans le dossier temporaire de la session.

**Têtes sans les noms (couples).**

| Mesure | Couples |
|---|---|
| Chaîne de tête exacte appariée (mesure du rapport précédent) | 151/300 |
| Les deux têtes géométriques sont justes | 253/300 |
| Les deux têtes géométriques sont appariées entre elles | 284/300 |
| **Une seule tête dans l'enfant** (paire au niveau ou au-delà des deux têtes nommées) | **230/300** |

Le ré-enracinement ne change presque rien ici (230 avec ou sans), puisqu'il a besoin des noms pour savoir où est la tête.

**Têtes sans les noms (animal par animal), selon la direction de la tête vue depuis la racine.**

| Direction dominante | Animaux | Tête géométrique juste |
|---|---|---|
| +y (en haut) | 260 | 255 |
| +x (en avant) | 67 | 57 |
| −x (en arrière) | 10 | 4 |
| −y (en bas) | 7 | 2 |
| ±z (sur le côté) | 3 | 3 |

La règle « le bout le plus en avant et en haut » est bonne quand la créature est orientée comme les autres. Elle échoue sur 13 des 20 créatures orientées autrement. Elle échoue aussi sur 13 créatures bien orientées, où une queue relevée ou une aile repliée dépasse la tête.

**Pattes avant et arrière, avec les noms.**

| Couples | Pattes possibles | Ratées | Ratées appariées à l'autre région |
|---|---|---|---|
| Un parent porte ≥ 4 pattes sur une chaîne | 136 | 30 (22 %) | 2 |
| Les autres | 708 | 37 (5 %) | 18 |

Le mécanisme : le thorax de l'insecte s'apparie à la poitrine du quadrupède. Ensuite, la règle « les accroches doivent se rejoindre dans l'enfant » (`_meet`) n'autorise ses pattes qu'en face des pattes avant. Les pattes arrière du quadrupède et les pattes restantes de l'insecte restent seules, et la chimère les garde toutes. L'accroche en série du commit 8747981 ne s'applique que si le thorax est resté sans partenaire, ce qui n'est pas le cas ici.

**Rigs dégénérés.** 22 animaux sur 347 ont au plus 8 articulations ou au plus 2 chaînes : serpents, vers, poissons sommaires, petites créatures riggées en une chaîne.

## 2. Ce que fait la littérature

### 2.1 Un nœud contre un segment : rigs dégénérés et thorax partagé

- **Distance d'édition des graphes de chocs** (Sebastian, Klein, Kimia, TPAMI 2004). Quatre opérations, chacune avec un coût : *splice* (retirer une branche feuille et recoller les deux autres), *contract* (retirer une branche entre deux nœuds de degré 3), *merge* (fusionner deux branches à un nœud de degré 2) et *deform*. Le chemin d'édition optimal se calcule en temps polynomial. Pour nous, *merge* et son inverse sont exactement « couper une chaîne pour qu'elle corresponde à deux chaînes de l'autre ».
- **Path similarity** (Bai, Latecki). Ils rappellent que les opérations de coupe et de fusion sont inévitables entre squelettes. Pour s'en passer, ils comparent les chemins géodésiques entre extrémités. C'est ce que fait déjà notre axe arrière → tête, mais nous appliquons ensuite le résultat chaîne par chaîne.
- **Appariement plusieurs-à-plusieurs** (Zaslavskiy, Bach, Vert, 2010). Une correspondance plusieurs-à-plusieurs se décompose en deux correspondances plusieurs-à-un, l'une dans chaque sens, et se résout par relaxation continue. Les méthodes locales plus anciennes y arrivaient en fusionnant des nœuds pendant l'optimisation.
- **Skeleton-Aware Networks** (Aberman et al., 2020). Leur pooling d'os ramène deux squelettes homéomorphes à un squelette commun, et leur dépooling recrée les os. C'est l'outil pour faire correspondre une colonne d'une chaîne à une colonne de cinq.
- **CharacterMixer** (2024). Deux chaînes restées sans partenaire sous une paire appariée sont appariées entre elles en 1-n, par exemple une tête d'un os contre une tête de quatre os. Notre fusion le fait déjà au niveau des arcs (union des paramètres d'arc). Il manque seulement de le faire au niveau de l'alignement des colonnes.
- **SAMoR** (arXiv 2607.02148, juillet 2026). Le mouvement de toute créature passe par **8 emplacements fonctionnels** : bas et haut du tronc, tête et cou, deux bras, deux jambes, queue. Les variantes indexées (« left leg1-4 », « wing1-4 ») tombent dans le même emplacement : six pattes d'insecte se partagent les emplacements « bras » et « jambes » sans conflit. Il n'y a **aucune contrainte d'arbre** : un emplacement est un ensemble d'articulations, pas un sous-arbre.
- **Muses** (2026). Les créatures sont assemblées région par région sur un graphe de corps, et les poissons sont traités comme « corps seul ». Une créature d'une seule chaîne y est un cas prévu, pas une exception.

**Ce qu'on en retient.** Tous ces travaux laissent un élément d'un squelette correspondre à **une partie** d'un élément de l'autre : un nœud à un segment, une chaîne à deux chaînes, une articulation de thorax à deux points d'accroche. Notre appariement reste un appariement de chaînes dans un arbre. C'est la cause commune de nos deux premières limites.

### 2.2 Trouver la tête sans noms

- **Orientation canonique.**
  - Scarvelis et al. (ICML 2025) estiment l'orientation en deux étapes. Une régression d'abord, à une symétrie octaédrique près, puis un « retourneur » qui choisit parmi les 24 orientations restantes. Sur ShapeNet, ils trouvent l'axe vertical 89 % du temps, contre 70 % pour Upright-Net. **Leurs échecs sont surtout des erreurs de 90° ou 180°, venues du retourneur** : pour un animal, c'est confondre la tête et la queue.
  - Ils rappellent que l'avant d'un objet n'est pas une grandeur géométrique : c'est une convention fonctionnelle. L'alignement par ACP n'est pas robuste aux formes asymétriques (Kazhdan et al., 2003).
  - Objaverse-OA (NeurIPS 2025) a dû orienter ses 14 832 modèles avec un modèle vision-langage puis à la main. CanoVerse (arXiv 2603.07144, 2026) publie un jeu d'objets orientés et un estimateur sans réentraînement. Je n'ai pas vérifié s'il couvre bien les animaux.
- **Plan de symétrie.** PRS-Net (Gao et al., TVCG) détecte les plans de symétrie par réflexion, sans supervision, en quelques millisecondes, sur une grille de voxels 32³. Il donne le plan sagittal d'un animal, donc la gauche et la droite. **Il ne dit pas où est l'avant.** Notre problème est le retournement avant/arrière, que la symétrie ne lève pas.
- **Étiquetage appris, avec les noms comme seule supervision.**
  - **SAMoR** associe les noms d'os à environ 130 groupes de synonymes, puis aux 8 emplacements. Il s'en sert **seulement pendant l'entraînement** : à l'inférence, le routage vient de l'attention apprise, à partir de la structure de l'arbre (distance en sauts, appartenance à une même chaîne) et du mouvement. Les noms couvrent 81 % des articulations de Truebones Zoo et 69 % de celles d'Objaverse-XL. Le papier ne donne pas de précision chiffrée de l'étiquetage, seulement des visualisations.
  - **SATA** (arXiv 2605.27055, 2026) fait décrire chaque articulation en phrases par un modèle multimodal, encodées ensuite par T5. L'utilisateur ne donne que quelques étiquettes d'ancrage (hanches, genoux, pattes), que le modèle propage. Le papier ne traite pas les nombres de pattes différents.
  - **AnyTop** (Gat et al., SIGGRAPH 2025) ajoute la description textuelle de chaque articulation aux caractéristiques, pour apprendre des correspondances entre squelettes. Son espace latent sert ensuite à la correspondance d'articulations.
  - **Rigel3D** (2026) étiquette chaque articulation en vocabulaire libre, dans l'ordre de la hiérarchie.

**Ce qu'on en retient.** L'état de l'art n'oriente pas les créatures par une règle : il apprend. Soit l'orientation de la forme, avec le retournement de 180° comme point faible connu. Soit l'étiquette des articulations, à partir des noms disponibles. La seconde voie est taillée pour nous : nous avons les noms, et les 26 erreurs viennent toutes du choix avant/arrière ou queue/tête.

### 2.3 Les rigs dégénérés

- Les riggeurs automatiques (UniRig, Puppeteer, Anymate, 2025 ; RigAnything) peuvent re-rigger une créature avec un squelette plus riche. Mais nos champs d'os et nos codes sont appris sur les rigs d'origine : changer le squelette de 22 créatures casse leur lien avec le cache de champs.
- CharacterMixer cite « chat contre araignée » parmi ses échecs, corrigés à la main dans une interface. Personne ne prétend apparier automatiquement des squelettes radicalement différents chaîne contre chaîne.

## 3. Pourquoi nos limites restent, au regard de la littérature

1. **Rigs dégénérés.** Notre alignement des colonnes (`align_paths`) apparie des chaînes entières. Une colonne d'une seule chaîne, qui va du bassin à la tête, ne peut correspondre qu'à une seule chaîne de l'autre parent, et le coût choisit la chaîne racine. La tête de l'autre reste seule, et l'enfant en a deux. C'est le cas que l'opération *merge* ou le 1-n de CharacterMixer traitent : couper la chaîne unique aux positions où l'autre colonne se divise.
2. **Thorax partagé.** Les pattes s'accrochent à un nœud de l'arbre, et deux pattes ne s'apparient que si leurs nœuds d'accroche se rejoignent dans l'enfant. Un thorax unique ne peut donc faire face qu'à un seul point du corps de l'autre parent. SAMoR et Muses n'ont pas cette contrainte : un membre s'accroche à une **région** du corps. Le placement exact vient ensuite.
3. **Tête sans noms.** La règle `x + y` encode l'hypothèse « les créatures regardent vers +x ». Elle est vraie pour 94 % du jeu et fausse pour le reste. Une seconde règle géométrique (l'épaisseur) ne la complète pas : elle se trompe ailleurs. La littérature confirme qu'il faut apprendre, ou orienter avec un modèle appris.

## 4. Les options, de la moins chère à la plus chère

| | Option | Règle | Coût | Gain attendu |
|---|---|---|---|---|
| **F** | Mesurer « une seule tête » au lieu de « la chaîne exacte » dans les évaluations | — | une heure | une mesure juste ; rien ne change dans les chimères |
| **A** | **Alignement continu des colonnes** : aligner les bouts de chaîne par position le long de l'axe arrière → tête, et couper une chaîne de l'autre parent là où il le faut (insérer une articulation virtuelle) | rigs dégénérés, colonnes de longueurs très différentes | moyen : `align_paths` et `_path_cost`, et la fusion qui sait déjà unir des paramètres d'arc | la plupart des 10 têtes restantes avec les noms |
| **B** | **Accroche par position sur le corps** : les membres s'apparient sans `_meet`, sur leur position le long de l'axe. Pour les pattes d'un même point, on prend la position du **pied**, pas celle de l'accroche, ce qui sépare les paires avant et arrière d'un insecte. Dans l'enfant, chaque membre fusionné pend à la position interpolée sur le corps fusionné, où l'on insère une articulation virtuelle. Remplace l'accroche en série | thorax partagé | élevé : `match_skeletons` et les constructeurs de `fuse`. L'enfant doit toujours redonner chaque parent aux poids 0 et 1 | une bonne part des 30 pattes ratées sur 136 dans ces couples |
| **C** | **Classifieur de régions appris** sur nos rigs nommés (les noms servent d'étiquettes), à partir de caractéristiques par chaîne : géométrie dans le repère de la racine, structure (profondeur, branchements, partenaire symétrique), épaisseur de surface. Petit modèle sur CPU, évalué en laissant de côté des groupes entiers | tête sans noms, et toutes les régions des rigs sans noms | moyen | au plus 26 têtes sur 347 par animal, plus les régions des membres sans noms (aujourd'hui 212/397 pattes avant) |
| D | Canonicaliser l'orientation en amont, avec un estimateur appris (Scarvelis et al., CanoVerse) | tête sans noms | élevé : touche les données de tout le pipeline, et risque de retournements de 180° | au plus 13 têtes |
| E | Re-rigger les rigs dégénérés avec un riggeur automatique | rigs dégénérés | très élevé : casse le lien avec le cache de champs | la même chose que A, en plus cher |

## 5. Évaluer

- **Têtes** : la mesure « une seule tête » de F, avec et sans les noms. Avec les noms aujourd'hui : têtes 292/302 au sens strict.
- **Pattes** : la couverture par région du rapport précédent, séparée entre couples avec et sans thorax partagé (aujourd'hui 30/136 et 37/708 ratées).
- **Rigs dégénérés** : les 22 rigs de ≤ 8 articulations ou ≤ 2 chaînes, appariés à 20 rigs ordinaires.
- **Tête sans noms (C)** : précision par animal (aujourd'hui 317/347 après ré-enracinement), en séparant les créatures bien et mal orientées.
- **Garde-fous** : les tests qui vérifient que l'enfant redonne exactement chaque parent aux poids 0 et 1 (`_ends_are_the_parents`, `_bones_are_the_parents`), dans les deux sens. Et une planche avant/après sur des couples insecte × quadrupède et serpent × quadrupède, qui manquent à la planche actuelle.

## Ce que j'en conclus (avis du rédacteur)

- **Faire F tout de suite.** Notre meilleure mesure sous-estimait d'un tiers la tête sans noms, et j'en avais tiré une conclusion trop forte sur l'orientation.
- **Puis A, puis B.** Ce sont les deux faces d'un même changement : passer d'un appariement de nœuds d'arbre à un appariement de positions le long du corps. La littérature y converge, et la fusion sait déjà insérer des articulations par paramètre d'arc. B règle la limite qui produit le plus de pattes en double. Il remplacerait aussi l'accroche en série, qui devient un cas particulier.
- **C ensuite, s'il reste du temps.** C'est le seul levier pour les rigs sans noms, qui sont un tiers des animaux. Mais il demande un vrai protocole d'évaluation, et il gagne moins de têtes que A et B ne gagnent de pattes.
- **Pas D ni E maintenant.** Ils coûtent beaucoup pour un petit gain, et D introduit le défaut même qu'on veut corriger.
- **Hors sujet ici :** les couples éloignés qui restent des assemblages à 50/50 sur la planche. Ça relève de la fusion des formes (SDEdit, rapport de fusion directe), pas de l'appariement.

## 6. Résultats des options F, A et B (2026-11-08, commits 29883da et 5d3ca57)

**Ce qui a été fait.**

- **F, la mesure** : `scripts/eval_matching.py`. Elle apparie les couples exactement comme la fusion (`fusion_chains`), avec ou sans les noms, et compte les enfants à **une seule tête**.
- **A, la découpe** : une colonne d'une seule chaîne est coupée là où la colonne de l'autre parent se divise (`cut_paths`). On ne coupe qu'au-dessus de l'articulation de la tête.
- **B, les copies du thorax** : un tronc en branche resté sans partenaire peut être accroché après plusieurs chaînes virtuelles de la colonne de l'autre parent, tout en gardant sa place d'origine. Chaque membre pend de la copie où il rencontre son partenaire, et seules les copies utilisées sont construites. L'enfant redonne toujours exactement chaque parent aux poids 0 et 1 : les deux copies coïncident alors avec l'os du parent.
- **Le rang des pieds** : la position du pied le long de l'axe horizontal du corps, rangée entre la patte la plus en arrière et la plus en avant. Elle sépare les pattes avant et arrière d'un même thorax quand les noms manquent. Sur les données nommées, elle est neutre (une patte de différence). Les deux tests synthétiques de thorax en ont besoin.
- **La région d'un membre** vient de sa chaîne du haut avant tout son sous-arbre. Certains rigs nomment les orteils des pattes arrière comme des doigts (`index`, `pinky`), et la majorité du sous-arbre lisait alors ces pattes comme des pattes avant. C'était faux à la fois pour l'appariement et pour la mesure. C'est pourquoi les dénominateurs des pattes changent entre les deux tableaux.

**Correction du diagnostic de §1.** Sur les 10 têtes ratées avec les noms :
- 3 venaient bien de rigs d'une seule chaîne. A les règle.
- **7 viennent de rigs dont la tête est la racine et porte directement les pattes** : une araignée et deux petites créatures « tout en tête ». Pour eux, apparier racine contre racine fond leur tête-corps avec le corps de l'autre parent. Je pense que c'est le bon comportement, et la mesure les compte à part (« tête-corps »).

**Mesure : 300 couples d'animaux qui nomment leur tête (graine 0).**

| Avec les noms | Une seule tête | Têtes | Membres avant | Membres arrière | Pattes, thorax partagé | Pattes, autres couples |
|---|---|---|---|---|---|---|
| Avant (8747981) | 290/293 | 292/302 | 356/397 | 421/447 | 106/136 | 671/708 |
| **Après** | **293/293** | **295/302** | **365/393** | **431/455** | **117/136** | **679/712** |

Toujours aucun membre apparié entre régions différentes (0/1154). Les 7 couples tête-corps sont comptés à part.

| Sans les noms | Une seule tête | Membres avant | Membres arrière | Pattes, thorax partagé | Ailes | Régions en conflit |
|---|---|---|---|---|---|---|
| Avant | 228/289 | 212/397 | 310/447 | 32/136 | 4/4 | 138/901 |
| Après | 228/289 | 214/393 | 314/455 | 34/136 | 3/4 | 140/908 |

Sans les noms, presque rien ne change, ce qui était attendu : les trois limites traitées concernent surtout les rigs nommés. L'aile perdue vient d'un couple où, sans les noms, une aile de l'insecte coûte moins cher en face d'une autre chaîne latérale.

Sur 300 couples de tout le test (humanoïdes compris) : une seule tête 297/297, membres avant 549/561, membres arrière 551/563.

**Planche** (`build/local_thorax/plate.png`, mêmes recettes que `build/local_regions`) :
- Les 6 couples à deux parents sont identiques à la planche précédente. Aucun ne passe par la découpe ni par les copies de thorax : le couple souris × abeille garde les mêmes appariements.
- La corrélation entre poids et part perçue passe de 0,959 à 0,953 (de 0,955 à 0,949 après régénération à t0 0,3). La baisse vient des recettes à trois parents, et **elle date du commit 8747981**, pas de ce passage : l'union à trois parents change entre 22adffd et 8747981, puis reste identique jusqu'ici. Sur la recette pingouin × 59c5baa2 × humain, la part perçue du troisième parent, à son poids de 60 %, tombe de 0,39 à 0,30.
- Une planche qui montre les copies de thorax demanderait des couples insecte × quadrupède dans le cache de champs des parents choisis à la main, qui n'en contient qu'un (souris × abeille).

**Ce qui reste.**

- **Pattes du thorax partagé, 19 sur 136 encore ratées.** 18 n'ont pas de partenaire libre : l'insecte a 6 pattes, le quadrupède 4, et les pattes en trop restent seules. Les autres sont des cas de coût.
- **Sans les noms** : 61 couples sur 289 gardent deux têtes. Il faudrait l'option C (classifieur appris), pas encore faite.
- **Les 7 couples tête-corps** : choix de conception, à revoir seulement si la planche montre un défaut.

## 7. Résultats de l'option C et d'une règle de côtés (2026-11-08, commits d044d62 à 60bfe76)

**Ce qui a été fait.**

- **Un noteur de têtes appris** (`data/axl/region_model.py`, poids dans `region_model.json`, entraîné par `scripts/train_region_model.py`). Un petit réseau de 64 × 64 unités note chaque chaîne d'un rig à partir de 24 caractéristiques : position et côté de ses bouts dans le repère de la racine, longueur, contact au sol, profondeur dans l'arbre, ce qu'elle porte, chaîne miroir, rangs en hauteur et vers l'avant. Les noms ne servent que d'étiquettes d'entraînement, comme chez SAMoR. Il a été entraîné sur 11 552 rigs nommés distincts du jeu d'entraînement (7 902 animaux et 3 650 humanoïdes), avec un softmax sur les chaînes de chaque rig. L'inférence se fait en numpy pur, et `head_chain` l'utilise quand un rig ne nomme pas sa tête. La règle « le plus en avant et en haut » reste le recours sans fichier de poids. La fusion sans noms garde le même temps : 12 ms par couple, grâce à un cache des dernières notes.
- **Ce qui a été essayé puis écarté :**
  - Prendre comme cible toutes les chaînes situées sous la tête nommée. Le modèle choisissait alors parfois une pièce buccale, qui décale l'axe du corps, et les pattes en souffraient (pattes avant 210 contre 256). La cible retenue est la seule chaîne de la tête nommée.
  - Inscrire la tête prédite comme une région HEAD, pour profiter aussi du réenracinement et de la découpe. Résultats identiques : seul compte le choix de la chaîne.
  - Ajouter à l'entraînement des copies tournées autour de la verticale. On gagne 4 têtes d'animaux, mais on perd celle du chien enraciné aux épaules et d'autres rigs canoniques des tests. Commité par erreur, puis annulé (60bfe76).
  - Un bonus d'alignement des colonnes pour les chaînes qui portent toutes deux un membre latéral relevé. Il dégradait le cas avec noms.
- **Une règle de côtés pour les membres non nommés** : quand les noms ne tranchent pas, un membre central (queue, mâchoire) ne s'apparie jamais avec un membre nettement latéral (patte, aile). Sans les noms, la confusion la plus fréquente était justement queue contre patte arrière (46 sur 137 conflits). Appliquée aussi aux membres nommés, la règle bloquait des paires justes ; elle est donc limitée aux cas sans noms.

**Tête trouvée par animal, sans les noms** (347 animaux du test, rigs non réenracinés) : règle 323, noteur 327. Humanoïdes : règle 1 099, noteur 1 120 sur 1 130.

**Mesure, sans les noms, sur les mêmes 300 couples d'animaux.**

| Sans les noms | Une seule tête | Têtes exactes | Membres avant | Membres arrière | Queues | Régions en conflit |
|---|---|---|---|---|---|---|
| Début de journée | 228/289 | 152/302 | 212/397 | 310/447 | 21/45 | 138/901 (15 %) |
| **Maintenant** | **246/289** | **241/302** | **256/393** | **333/455** | **28/45** | **86/1015 (8 %)** |

Avec les noms, rien ne recule : une seule tête 293/293, pattes avant 366/393, pattes arrière 436/455, thorax partagé 118/136, aucun conflit.

Tous groupes confondus, sans les noms : une seule tête 268/297 → 281/297, pattes avant 476 → 514 sur 561, conflits 28 → 15.

**Ce qui reste, sans les noms.**

- 43 couples d'animaux sur 289 gardent deux têtes.
- 20 animaux sur 347 ont une tête mal choisie, surtout des créatures tournées dans une autre direction. Les copies tournées n'ont pas réglé ce point sans en casser d'autres.
- Les ailes appariées aux pattes avant restent la principale confusion de régions. Elle est défendable, l'aile d'un oiseau ou d'une chauve-souris étant un membre antérieur.

## 8. Régions des membres apprises (2026-11-09, commit f852128)

**Pourquoi.** Sans les noms, 84 membres avant restaient seuls alors que la tête était bien appariée, contre 27 avec les noms. Pour 60 d'entre eux, le partenaire juste existait, à un coût de 2,1 à 2,9 (médiane 2,4). C'est juste au-dessus du seuil de 2 (deux membres seuls coûtent 2 × 1,0). Avec les noms, le bonus de région de −1,5 les fait passer. Côté têtes, les 43 couples à deux têtes viennent pour 41 d'entre eux d'une tête mal choisie, et ces erreurs se concentrent sur une vingtaine de rigs : créatures tournées vers z, tête nommée sur un côté, tête collée à la racine. Un détecteur de l'axe gauche-droite par chaînes jumelles n'en aurait corrigé que 2 ou 3.

**Ce qui a été fait.** La seconde moitié de l'option C :

- **Un classifieur de régions des membres** (`data/axl/limb_model.py`, poids dans `limb_model.json`, entraîné par `scripts/train_limb_model.py`). Pour chaque membre qui pend du corps, il donne les probabilités qu'il soit un accessoire de tête, une queue, une aile, un membre avant ou un membre arrière. Il lit 28 caractéristiques prises dans le repère du corps : position le long du corps, pied et rang du pied, direction, portée, contact au sol, côté, ce que le membre porte, hauteurs, membre miroir, rangs parmi les membres.
- **Son entraînement** porte sur 62 746 membres nommés de 12 506 rigs d'entraînement, vus comme la fusion voit un rig sans noms : la tête et le corps viennent du noteur de têtes.
- **Sa précision** sur le test est de 87 % des membres d'animaux (avant 548/642, arrière 655/709, queues 115/133, ailes 20/50) et de 99 % de ceux des humanoïdes.
- **Son usage dans `_limb_cost`** : quand les noms ne tranchent pas, le terme de région devient son espérance sous les probabilités des deux membres. Même région : −1,5. Avant contre arrière : +0,5. Régions incompatibles : +1,0. Un membre nommé compte comme certain. Avec les noms des deux côtés, rien ne change.

**Mesure sans les noms, sur les mêmes 300 couples d'animaux.**

| Sans les noms | Membres avant | Membres arrière | Thorax partagé | Autres pattes | Queues | Régions en conflit |
|---|---|---|---|---|---|---|
| Avant ce modèle | 256/393 | 333/455 | 38/136 | 551/712 | 28/45 | 86/1015 |
| **Avec** | **290/393** | **369/455** | **56/136** | **603/712** | **32/45** | **68/1075** |

Tous groupes confondus, sans les noms : membres avant 514 → 527 sur 561, arrière 516 → 538 sur 563, thorax partagé 12 → 21 sur 32, conflits 15 → 9. Avec les noms, rien ne bouge. Les têtes ne bougent pas non plus (246/289) : le modèle ne touche que les membres. La fusion sans noms passe de 12 à 16 ms par couple.

**Ce qui a été essayé puis écarté.** Une première version mesurait la direction des membres et la position des pieds sur l'axe du corps, qui monte vers la tête. Elle gagnait un peu plus (avant 298, arrière 376, thorax 65), mais classait arrière les pattes avant du chien des tests, et le test insecte contre chien échouait. La version gardée prend l'axe horizontal et ajoute le rang des pieds parmi les membres. Choisir la première sur ces 300 couples aurait réglé le modèle sur le jeu de test.

**Limite.** Le chien jouet des tests a des pattes de 2 articulations, bien moins que les rigs d'apprentissage. Le modèle ne lui donne que 21 à 23 % de chances d'avant pour ses pattes avant, contre 0 % pour ses pattes arrière : le classement est juste, la certitude faible. Le test vérifie ce classement, pas la classe gagnante.

## 9. Pattes de thorax sans noms, et un choix en attente (2026-11-09, commit 5e11685)

**Diagnostic.** Sans les noms, les pattes d'un thorax partagé sont appariées 56 fois sur 136, contre 118 avec. Environ la moitié des pertes vient d'une tête mal choisie. Pour l'autre moitié, la tête est bonne, mais la paire juste coûte trop cher. Le thorax porte toutes ses pattes depuis un même point. Quand les pattes avant de l'autre parent ne touchent pas le sol, elles n'ont pas de rang de pied, et l'appariement compare alors des positions d'accroche que le thorax ne peut pas donner. S'y ajoutent une direction et un contact au sol différents.

**Essayé puis écarté.**

- Classer aussi les membres latéraux qui ne touchent pas le sol : sans les noms, membres avant 290 → 286 et conflits 68 → 74. Ailes et bras faussent le rang.
- Comparer la position absolue des pieds quand un rang manque : aucun effet.
- Doubler le poids des régions devinées (réglé sur des couples du jeu d'entraînement, grâce à `eval_matching --split train`). Sur le test, les animaux gagnent, mais trois tests sur des rigs jouets échouent : le modèle devine mal le chien jouet, dont les pattes n'ont que 2 os, et le poids double son erreur.

**Correction gardée.** `_limb_cost` ne plafonne plus le coût à zéro par le bas. Avec un bonus de région, deux paires de formes différentes tombaient toutes deux à zéro, et l'affectation pouvait croiser les membres. Un rig fusionné avec lui-même en était l'exemple. Sans les noms : membres arrière 369 → 375, queues 32 → 33. Avec les noms, rien ne change.

**Option en attente de décision : modèle entraîné aussi sur des rigs simplifiés.** `train_limb_model.py --decimate` ajoute une copie de chaque rig où chaque chaîne ne garde que ses deux bouts. Le modèle (non commité, `build/limb_model_dec.json`) lit alors bien les rigs simples : le chien jouet a ses pattes avant à 83–86 % avant. Avec un poids de 2, sur les mêmes 300 couples d'animaux sans les noms :

| Sans les noms | Membres avant | Membres arrière | Thorax partagé | Régions en conflit |
|---|---|---|---|---|
| Commité (5e11685) | 290/393 | 375/455 | 57/136 | 68 |
| Rigs simplifiés, poids 2 | **313/393** | **387/455** | **73/136** | **44** |

Mais ce modèle lit les ailes horizontales de l'oiseau des tests comme des membres avant (85–89 %), qui s'apparient donc aux pattes avant du chien. `test_match_bird_wings_stay_unmatched` et `test_fuse_unmatched_part_shrinks_to_its_attach` exigent l'inverse : les ailes restent à part et rétrécissent selon leur poids. Anatomiquement, c'est défendable, l'aile étant un membre antérieur. Mais c'est un choix sur ce que doit devenir une chimère chien × oiseau, pas un détail technique.

## 10. Le choix des ailes contourné (2026-11-09, commit a0e46de)

Sans décision sur les ailes, le comportement des tests est gardé : chez une chimère chien × oiseau, les ailes restent à part. Le modèle des rigs simplifiés lisait les ailes de l'oiseau jouet comme des membres avant, parce qu'il connaissait mal les ailes : 19 sur 50 au test, pour 3 % des exemples. Il est réentraîné avec en plus `--balance 0.5`, chaque classe étant pondérée dans la perte par l'inverse de la racine de sa fréquence. Les ailes passent à 28 sur 50, et celles de l'oiseau jouet à environ 45 % « aile » pour 50 % « avant ». Le poids des régions devinées est réglé à 1,5 sur des couples du jeu d'entraînement : il réduit les conflits de 77 à 58 à pattes égales. Au poids 2, deux tests de rigs jouets échouent encore.

| Sans les noms (300 couples d'animaux du test) | Membres avant | Membres arrière | Thorax partagé | Queues | Régions en conflit |
|---|---|---|---|---|---|
| Début de journée (avant le modèle de membres) | 256/393 | 333/455 | 38/136 | 28/45 | 86 |
| 5e11685 | 290/393 | 375/455 | 57/136 | 33/45 | 68 |
| **a0e46de** | **307/393** | **375/455** | **70/136** | **34/45** | **40** |

Avec les noms, rien ne change. Tous groupes confondus, sans les noms : membres avant 525/561, arrière 537/563, thorax partagé 22/32, conflits 6 (15 au départ). Toute la suite passe.

Les poids de 1 et 2 sans pondération restent dans `build/` (non suivi). Le choix des ailes reste ouvert. Si l'utilisateur veut que les ailes fusionnent avec les pattes avant, le modèle sans pondération au poids 2 gagne encore quelques pattes (avant 313, arrière 387, thorax 73, conflits 44).

## Sources

- Recognition of shapes by editing their shock graphs (Sebastian, Klein, Kimia, TPAMI 2004) — [PDF](https://typeset.io/pdf/recognition-of-shapes-by-editing-shock-graphs-3xl41436tg.pdf), [cours de Princeton sur les opérations](https://www.cs.princeton.edu/courses/archive/fall03/cs597D/lectures/topological.pdf)
- Path Similarity Skeleton Graph Matching (Bai, Latecki) — [PDF](https://typeset.io/pdf/path-similarity-skeleton-graph-matching-195hbaq39i.pdf)
- Many-to-Many Graph Matching: a Continuous Relaxation Approach (Zaslavskiy, Bach, Vert, 2010) — [arXiv 1004.4965](https://ar5iv.arxiv.org/html/1004.4965)
- Skeleton-Aware Networks for Deep Motion Retargeting (Aberman et al., 2020) — [arXiv 2005.05732](https://arxiv.org/pdf/2005.05732)
- CharacterMixer: Rig-Aware Interpolation of 3D Characters (Zhan, Fu, Ritchie, 2024) — [arXiv 2402.15580](https://arxiv.org/abs/2402.15580)
- SAMoR: Motion Modelling for Articulated Objects of Any Skeleton and Topology — [arXiv 2607.02148](https://arxiv.org/html/2607.02148)
- Semantic-Aware Motion Encoding for Topology-Agnostic Character Animation (SATA) — [arXiv 2605.27055](https://arxiv.org/html/2605.27055)
- AnyTop: Character Animation Diffusion with Any Topology (Gat et al., 2025) — [arXiv 2502.17327](https://arxiv.org/html/2502.17327v2)
- Rigel3D: Rig-aware Latents for Animation-Ready 3D Asset Generation — [arXiv 2605.13129](https://arxiv.org/html/2605.13129v1)
- SkelMo: Universal Skeletal Motion Generation for 3D Rigged Shapes — [arXiv 2606.01518](https://arxiv.org/html/2606.01518)
- Muses: Designing, Composing, Generating Nonexistent Fantasy 3D Creatures without Training — [arXiv 2601.03256](https://arxiv.org/html/2601.03256)
- Symmetry-Robust 3D Orientation Estimation (Scarvelis et al., ICML 2025) — [arXiv 2410.02101](https://arxiv.org/html/2410.02101v4)
- CanoVerse: 3D Object Scalable Canonicalization and Dataset for Generation and Pose — [arXiv 2603.07144](https://arxiv.org/pdf/2603.07144)
- Orientation Matters: Making 3D Generative Models Orientation-Aligned (Objaverse-OA, NeurIPS 2025) — [arXiv 2506.08640](https://arxiv.org/html/2506.08640v2)
- PRS-Net: Planar Reflective Symmetry Detection Net for 3D Models (Gao et al.) — [arXiv 1910.06511](https://arxiv.org/pdf/1910.06511v6)
- One Model to Rig Them All: Diverse Skeleton Rigging with UniRig — [arXiv 2504.12451](https://arxiv.org/html/2504.12451)
- RigAnything: Template-Free Autoregressive Rigging — [arXiv 2502.09615](https://arxiv.org/html/2502.09615v1)
