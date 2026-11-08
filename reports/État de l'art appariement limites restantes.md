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
