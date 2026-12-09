# État de l'art : fondre deux têtes en une seule

Date : 2026-11-09. Branche : `feat/bone-fields`, après le commit a0e46de (régions des membres apprises).

**Question.** Une chimère doit avoir une seule tête, et cette tête doit mêler les traits des deux parents au lieu de les superposer. Où en est le projet sur ces deux points, et que propose la littérature, à jour de novembre 2026 ?

**Ce que ce document ne refait pas :**
- l'appariement des squelettes ([`État de l'art appariement des squelettes.md`](État%20de%20l'art%20appariement%20des%20squelettes.md) et [`… limites restantes.md`](État%20de%20l'art%20appariement%20limites%20restantes.md)) ;
- le choix entre fusion directe et régénération ([`État de l'art fusion directe.md`](État%20de%20l'art%20fusion%20directe.md)).

Il ne reprend de ces rapports que ce qui touche la tête.

## En bref

1. **La fusion des têtes pose deux problèmes distincts.**
   - **Le squelette : n'avoir qu'une tête.** C'est réglé quand les os sont nommés (293/293). Sans les noms, 43 couples d'animaux sur 289 gardent encore deux têtes, presque tous parce que la tête d'un parent est mal choisie.
   - **La forme : une tête qui mêle les deux parents.** Ce point n'a jamais été traité en tant que tel. La fusion directe (`pipeline/field_blend.py`) lit chaque parent le long de l'os de tête et fait la moyenne des deux champs. Rien n'aligne le museau sur le bec, ni les yeux sur les yeux.
2. **La littérature est nette sur la forme.** Moyenner deux champs implicites sans correspondance donne des **traits fantômes** : un bec à moitié présent, deux mâchoires décalées. Toutes les méthodes récentes de morphing passent par une correspondance avant de mélanger (4Deform, NISE, DIF-Net), ou bien régénèrent la forme dans un modèle génératif (MorphAny3D, SDEdit).
3. **Trouver les correspondances entre têtes d'espèces différentes est devenu faisable sans annotation.**
   - **Caractéristiques de modèles d'images projetées sur la surface :** Diff3F, Neural Semantic Surface Maps, DenseMatcher.
   - **Caractéristiques de générateurs 3D :** HNSR, SIGGRAPH Asia 2025.
   - **Recalage appris de têtes non humaines :** RegHead, juillet 2026, environ 5 s par tête.
   - Les deux premières familles sont trop lourdes pour la fusion en direct. En revanche, nos parents viennent d'une bibliothèque fixe, donc tout ce qui se calcule par parent peut se précalculer.
4. **Notre représentation offre une correspondance gratuite que nous n'utilisons pas.** L'auto-encodeur de champs porte des **ancres de surface** par articulation, avec une position et un latent chacune. Les apparier entre les deux têtes, puis interpoler positions et latents, revient à faire chez nous ce que DIF-Net fait avec son gabarit. C'est l'option la moins chère : sans entraînement et testable sur le PC.
5. **Ma recommandation, dans l'ordre :**
   - mesurer d'abord la tête seule, car aucune mesure actuelle ne la regarde ;
   - ensuite essayer l'appariement des ancres de tête ;
   - puis une régénération limitée à la tête (SDEdit masqué) ;
   - garder la correspondance par caractéristiques d'images comme recours précalculé.

---

## 1. Où en sont les têtes

### 1.1 Une seule tête dans le squelette

Les mesures portent sur les 300 couples d'animaux du test qui nomment leur tête (graine 0, `scripts/eval_matching.py`).

| | Une seule tête |
|---|---|
| Avec les noms | 293/293 (plus 7 couples où la tête est aussi le corps, comptés à part) |
| Sans les noms, au départ | 228/289 |
| Sans les noms, avec le noteur de têtes appris | **246/289** |

Sur les 43 couples restants sans les noms, 41 viennent d'une tête mal choisie. Ces erreurs se concentrent sur une vingtaine de rigs : créatures tournées vers z, tête nommée sur un côté, tête collée à la racine. Le noteur trouve la tête de 327 animaux sur 347. Ont déjà été essayés puis écartés :
- les copies tournées autour de la verticale ;
- la chaîne la plus épaisse prise pour la tête (260/347) ;
- un détecteur de l'axe gauche-droite, qui n'aurait corrigé que 2 ou 3 rigs.

### 1.2 Une seule tête dans la forme

Quand les deux chaînes de tête sont appariées, la fusion directe procède ainsi (`pipeline/field_blend.py`) :
- Chaque point interrogé près de l'os de tête de l'enfant est déplacé le long de cet os jusque dans chaque parent.
- Le décalage est **tourné mais pas mis à l'échelle**, pour que chaque parent garde l'épaisseur de ses membres.
- Le champ de l'enfant est la **moyenne des logits** des parents, pondérée par les poids de la partie.

Pour une tête, cela a trois conséquences, que je déduis du code et que les planches ne montrent qu'à basse résolution :
- **Là où les deux têtes se recouvrent**, le crâne commun sort bien.
- **Un trait qu'un seul parent possède à un endroit donné**, comme le bec qui dépasse du museau ou une corne, reçoit la moyenne d'un logit « dedans » et d'un logit « dehors ». Selon le poids, le trait apparaît en entier, à moitié, ou disparaît d'un coup. C'est un fondu de seuil, pas une transformation du trait.
- **Deux traits homologues placés à des endroits différents**, comme les yeux d'un chien et ceux d'une poule, ne se rejoignent jamais. Au mieux, on voit deux paires d'yeux affaiblies.

Les autres pistes déjà essayées n'y changent rien :
- **SDEdit à t0 = 0,3** sur `appendage_v1` fond les fragments en un seul corps (r 0,957), mais les parties collées restent collées.
- **La passe visage dense** (étape 2b, `checkpoints/head_trial3`) a été mise en pause : sa qualité ne passait pas (écart 0,0235 pour un seuil de 0,018).

**Aucune mesure actuelle ne regarde la tête seule.** La corrélation poids / part perçue se calcule sur toute la créature.

## 2. Ce que fait la littérature

### 2.1 Moyenner deux champs sans correspondance : l'échec connu

- **NISE** interpole linéairement deux SDF pré-entraînées. 4Deform (CVPR 2025) lui reproche de ne pas contrôler les formes intermédiaires, et propose à la place une déformation guidée par une correspondance, même bruitée et incomplète, qui accepte les changements de topologie ([arXiv 2502.20208](https://arxiv.org/html/2502.20208v1), [supplément](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Sang_4Deform_Neural_Surface_CVPR_2025_supplemental.pdf)).
- **Sang et al.** (ICLR 2025) apprennent un champ de vitesse lisse qui transporte la surface, plutôt que de mélanger deux champs ([arXiv 2501.14038](https://arxiv.org/html/2501.14038v1)).
- **FLOWING** (NeurIPS 2025) attribue les **fantômes** des morphings neuronaux aux déformations mal contraintes ([diapositives](https://neurips.cc/media/neurips-2025/Slides/116569.pdf)).
- **Buonomo et al.** (SGP 2025) contraignent le volume pour éviter qu'une partie disparaisse puis réapparaisse ailleurs, ce qui est exactement le fondu de seuil décrit en §1.2 ([article](https://perso.liris.cnrs.fr/jdigne/articles/buonomo25.pdf)).

**Établi :** un morphing propre entre deux formes passe soit par une correspondance, soit par un transport. La moyenne directe sert de base de comparaison.

### 2.2 Correspondances entre têtes d'espèces différentes

- **À l'intérieur d'un auto-encodeur implicite.** DIF-Net (CVPR 2021) écrit chaque forme comme un **gabarit partagé** plus un champ de déformation propre à l'instance. La correspondance dense sort de l'apprentissage, sans aucune étiquette ([CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Deng_Deformed_Implicit_Field_Modeling_3D_Shapes_With_Learned_Dense_Correspondence_CVPR_2021_paper.html)). Deep Implicit Templates fait de même ([arXiv 2011.14565](https://fugumt.com/fugumt/paper_check/2011.14565v2_enmode)). Ces travaux restent limités à une catégorie à la fois.
- **Par des modèles d'images.**
  - **Diff3F** (CVPR 2024) projette sur des surfaces non texturées les caractéristiques d'un modèle de diffusion d'images, sans entraînement. Il apparie des formes d'espèces, de poses et de topologies différentes ([arXiv 2311.17024](https://arxiv.org/html/2311.17024v2)).
  - **Neural Semantic Surface Maps** (Eurographics 2024) part d'appariements d'images bruités sur des rendus, puis en tire une carte continue et bijective entre deux formes non isométriques ([diglib](https://diglib.eg.org/handle/10.1111/cgf15005)). Ses formes doivent être de genre zéro.
  - **DenseMatcher** (ICLR 2025) affine ces caractéristiques par un réseau 3D, puis résout la correspondance par cartes fonctionnelles. Il gagne 43,5 % sur Diff3F et d'autres bases ([arXiv 2412.05268](https://arxiv.org/abs/2412.05268)).
- **Par des générateurs 3D.** HNSR (SIGGRAPH Asia 2025) lit des caractéristiques globales puis locales dans un générateur 3D pré-entraîné et apparie du grossier au fin, sans entraînement, y compris entre catégories ([arXiv 2509.17431](https://arxiv.org/abs/2509.17431)).
- **Spécifique aux têtes non humaines.** RegHead (juillet 2026) recale en une passe une tête neutre d'animal, de créature ou de personnage stylisé :
  - il prédit les transformations de quelques milliers d'ancres, puis les propage par skinning ;
  - il prend environ 5 s par tête, contre jusqu'à 30 min pour l'optimisation ;
  - il est entraîné sur environ 20 000 têtes synthétiques ([alphaXiv 2607.12206](https://www.alphaxiv.org/abs/2607.12206)).
  
  Il vise les expressions d'une même tête, pas deux têtes d'espèces différentes. Son schéma « ancres + propagation » est pourtant très proche de nos ancres de surface.

**Établi :** la correspondance entre espèces sans annotation marche, au prix d'un modèle d'images ou d'un générateur 3D. **Mon avis :** ce prix se paie une seule fois par parent de la bibliothèque, pas à chaque fusion.

### 2.3 Régénérer la tête plutôt que la mélanger

- **MorphAny3D** (2026) mélange les latents structurés de deux objets **dans l'attention** de TRELLIS. Il obtient des morphings entre catégories nettement préférés aux interpolations directes (FID 112 contre 151 à 409) ([arXiv 2601.00204](https://arxiv.org/html/2601.00204)). Le rapport précédent l'a écarté pour son coût : 24 Go de mémoire et des dizaines de secondes par créature.
- **BlendedPC** (ICCV 2025) édite **une région** d'un nuage de points par diffusion, en gardant le reste intact. Il bat une base de type RePaint, qui bruite et débruite seulement sous un masque ([arXiv 2507.15399](https://arxiv.org/abs/2507.15399v1)).
- **Muses** (CVPR 2026) compose les parties grossièrement, puis laisse un générateur fort régénérer les détails. Une tête de cerf sur un corps de poulpe y est une partie choisie, pas un mélange ([arXiv 2601.03256](https://arxiv.org/html/2601.03256v2)).

**Établi :** la régénération limitée à une région est une technique courante en 2025. **Non vérifié :** je n'ai trouvé aucun travail qui mêle deux têtes d'espèces différentes en une tête intermédiaire ; les travaux de créatures choisissent une tête.

### 2.4 Trouver la tête sans les noms

- Les générateurs de squelettes récents produisent un squelette, des poids de peau et un nom par articulation dans leur sortie : UniRig (SIGGRAPH 2025, [arXiv 2504.12451](https://arxiv.org/abs/2504.12451v1)), Puppeteer ([arXiv 2508.10898](https://arxiv.org/abs/2508.10898v1)) et Anymate. **Non vérifié :** je n'ai pas trouvé comment ces noms sont prédits ni avec quelle précision.
- Notre noteur appris, entraîné sur les noms pris comme étiquettes, suit déjà la voie de la littérature (SAMoR, rapport précédent). Les erreurs restantes sont des rigs atypiques, pour lesquels rien de ce qui a été lu ne promet mieux.

## 3. Les options, de la moins chère à la plus chère

| Option | Ce qu'elle fait | Coût | Ce qu'elle doit régler |
|---|---|---|---|
| **M. Mesure de tête** | Isole les points de l'enfant les plus proches des os de tête, et mesure sur cette zone la part perçue de chaque parent, le nombre de morceaux et l'épaisseur. Ajoute une planche zoomée sur les têtes. | Quelques heures, CPU | Savoir de quoi souffrent vraiment les têtes |
| **A. Ancres de tête appariées** | Apparie les ancres de surface des articulations de tête des deux parents dans le repère de la tête (position mise à l'échelle de la tête, plus distance des latents, algorithme hongrois). L'enfant reçoit des ancres interpolées, positions et latents. Un seul champ est décodé au lieu de deux moyennés. | Une journée, sans entraînement, PC | Les traits homologues se rejoignent, un trait propre à un parent rétrécit au lieu de clignoter |
| **B. Alignement d'échelle de la tête** | Avant la moyenne des logits, ajuste par une transformation affine la tête de chaque parent sur l'étendue de la tête de l'enfant (longueur du museau, largeur), au lieu d'une simple rotation. | Une demi-journée | Une version grossière de A, si les latents ne s'interpolent pas |
| **C. SDEdit masqué sur la tête** | Bruite seulement les points de la tête, à la manière de RePaint, et les débruite avec `appendage_v1` sur le squelette fusionné, le corps restant fixe. Variante : le modèle de tête dense `head_trial3`. | Une journée, GPU local | Fondre ce qu'A laisse collé, sans toucher au corps |
| **D. Correspondance précalculée par caractéristiques d'images** | Pour chaque parent de la bibliothèque, calcule une fois des caractéristiques à la Diff3F ou DenseMatcher sur sa tête. À la fusion, les points de tête s'apparient par ces caractéristiques et guident l'appariement des ancres. | Plusieurs jours, un modèle d'images sur le PC, stockage par parent | Les têtes très différentes (bec contre museau), où la géométrie seule se trompe |
| **E. Têtes sans noms** | Les 43 couples restants : soit accepter, soit noter la tête sous plusieurs orientations et voter. | Une demi-journée par essai | Une dizaine de couples au mieux, d'après §1.1 |

**Les risques :**
- **Pour A.** Le décodeur lit les 3 ancres les plus proches de chaque articulation voisine. Des latents interpolés entre deux créatures peuvent tomber hors de ce qu'il connaît : l'échec du générateur de codes montre que les codes sont fragiles. A se juge donc sur la planche, contre la fusion actuelle.
- **Pour C.** Le SDEdit global a montré qu'à t0 ≥ 0,7 on recopie la fusion, et qu'à t0 = 0 on perd l'identité. Sur une tête seule, la fenêtre utile est inconnue.

## 4. Évaluer

- **Une seule tête :** `eval_matching.py`, avec et sans les noms, comme aujourd'hui.
- **Tête mêlée :**
  - la part perçue de chaque parent sur la zone de tête (M), qui doit suivre le poids ;
  - le nombre de morceaux de la tête, qui doit valoir 1 ;
  - les traits fantômes : la part des points de tête dont le logit fusionné est proche de zéro alors que les parents sont nettement d'accord ou en désaccord.
- **Contrôles :** aux poids 100/0 et 0/100, la tête de l'enfant doit être exactement celle du parent. A, B et C doivent garder cette propriété.
- **Planche :** les 6 couples habituels, plus des couples choisis pour leurs têtes (chien × poule, souris × abeille, renard × fée, éléphant à trompe), avec un gros plan sur la tête.

## Ce que j'en conclus (avis du rédacteur)

- **La partie squelette est presque finie.** Les 43 couples restants sont des rigs atypiques, et la littérature lue ne promet rien de mieux que le noteur appris. Je ne recommande pas d'y passer plus de temps avant d'avoir traité la forme.
- **La partie forme n'a jamais été attaquée, et la littérature dit pourquoi elle échoue** : moyenne sans correspondance. Notre auto-encodeur porte déjà, avec ses ancres de surface, l'outil de correspondance que DIF-Net et RegHead construisent. Je commencerais par M puis A. C n'interviendrait que si A laisse des raccords visibles, et D seulement si les têtes très différentes résistent.
- **Hors sujet ici :** la netteté des visages (voile de surface, passe visage). Une tête bien mêlée mais floue restera floue. C'est l'affaire du modèle de surface, pas de la fusion.

## Sources

- 4Deform, CVPR 2025 : [arXiv 2502.20208](https://arxiv.org/html/2502.20208v1), [supplément](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Sang_4Deform_Neural_Surface_CVPR_2025_supplemental.pdf)
- Implicit Neural Surface Deformation with Explicit Velocity Fields, ICLR 2025 : [arXiv 2501.14038](https://arxiv.org/html/2501.14038v1)
- FLOWING, NeurIPS 2025 : [diapositives](https://neurips.cc/media/neurips-2025/Slides/116569.pdf)
- Volume Preserving Neural Shape Morphing, SGP 2025 : [PDF](https://perso.liris.cnrs.fr/jdigne/articles/buonomo25.pdf)
- Deformed Implicit Field (DIF-Net), CVPR 2021 : [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Deng_Deformed_Implicit_Field_Modeling_3D_Shapes_With_Learned_Dense_Correspondence_CVPR_2021_paper.html)
- Deep Implicit Templates : [arXiv 2011.14565](https://fugumt.com/fugumt/paper_check/2011.14565v2_enmode)
- Diff3F, CVPR 2024 : [arXiv 2311.17024](https://arxiv.org/html/2311.17024v2), [projet](https://diff3f.github.io)
- Neural Semantic Surface Maps, Eurographics 2024 : [diglib](https://diglib.eg.org/handle/10.1111/cgf15005), [arXiv 2309.04836](https://arxiv.org/abs/2309.04836v3)
- DenseMatcher, ICLR 2025 : [arXiv 2412.05268](https://arxiv.org/abs/2412.05268)
- Hierarchical Neural Semantic Representation, SIGGRAPH Asia 2025 : [arXiv 2509.17431](https://arxiv.org/abs/2509.17431)
- RegHead, 2026 : [alphaXiv 2607.12206](https://www.alphaxiv.org/abs/2607.12206)
- MorphAny3D, 2026 : [arXiv 2601.00204](https://arxiv.org/html/2601.00204)
- Blended Point Cloud Diffusion, ICCV 2025 : [arXiv 2507.15399](https://arxiv.org/abs/2507.15399v1)
- Muses, CVPR 2026 : [arXiv 2601.03256](https://arxiv.org/html/2601.03256v2)
- DreamBeast : [arXiv 2409.08271](https://web3.arxiv.org/pdf/2409.08271)
- UniRig, SIGGRAPH 2025 : [arXiv 2504.12451](https://arxiv.org/abs/2504.12451v1) ; Puppeteer : [arXiv 2508.10898](https://arxiv.org/abs/2508.10898v1)

## 5. Résultats de la mesure M (2026-11-09)

**Ce qui a été fait.**

- **Les mesures** (`pipeline/head_measure.py`) :
  - La zone de tête commence, pour chaque parent, à son os nommé « tête » le plus haut. S'il n'en nomme aucun, elle commence au bout de sa chaîne de tête. La zone de l'union part de l'os le plus profond au-dessus de ces débuts. Le cou est donc exclu, même chez la girafe dont la chaîne de tête comprend tout le cou, et une tête que le parent ne nomme pas n'est pas perdue.
  - Les points de l'enfant les plus proches d'un os de cette zone forment sa tête.
  - La tête de chaque parent est amenée rigidement sur l'os de tête de l'enfant (translation et rotation, sans changement d'échelle).
- **Le script** (`scripts/head_plates.py`) :
  - Il porte sur les 6 couples de la planche, aux poids 100/0, 80/20, 50/50, 20/80 et 0/100.
  - Il mesure la fusion directe (32 768 points de surface) et le SDEdit à t0 = 0,3.
  - La planche zoomée est `build/local_heads/heads.png`, les chiffres sont dans `heads.json`.

**Résultats (moyennes sur les 6 couples).**

| Poids du parent A | Part perçue de A, directe | Part de A, SDEdit 0,3 | Surface de seuil, directe | Écart à la tête la plus proche, directe / SDEdit |
|---|---|---|---|---|
| 100 % | 0,945 | 0,850 | 0,1 % | 0,013 / 0,038 |
| 80 % | 0,833 | 0,777 | 7,7 % | 0,047 / 0,060 |
| 50 % | 0,631 | 0,613 | 14,8 % | 0,089 / 0,099 |
| 20 % | 0,335 | 0,338 | 9,0 % | 0,094 / 0,096 |
| 0 % | 0,102 | 0,189 | 0,9 % | 0,027 / 0,055 |

- Corrélation entre le poids et la part perçue de la tête : 0,922 en fusion directe, 0,917 avec le SDEdit. Sur toute la créature, elle valait 0,958 (§1.2 du rapport de fusion directe).
- Contrôle aux poids extrêmes : la tête de l'enfant est reconnue à 0,92 en fusion directe, et à 0,83 seulement avec le SDEdit.

**Lecture.**

1. **La surface de seuil prévue en §1.2 existe bien.** En moyenne, 15 % de la surface de la tête à 50/50 se trouve là où un parent est franchement dedans et l'autre franchement dehors. Le maximum est de 43 % (girafe × poisson à 50/50), suivi de 30 % (rat × abeille à 80/20) et 23 % (éléphant × crocodile à 20/80). Sur la planche, ces têtes sont déchirées ou faites de pans à moitié présents.
2. **Un second défaut n'était pas prévu : la petite tête est avalée.** Chez le chien × oiseau et le loup × fée, la surface de seuil reste faible (1 à 3 %), mais la tête de l'oiseau ou de la fée disparaît dans celle du chien ou du loup. À 50/50, la tête est perçue à 0,82 comme celle du chien, et encore à 0,59 à 20/80. La petite tête tient presque entièrement à l'intérieur de la grande, et la moyenne des champs la noie. Le parent A est souvent le plus gros, d'où la part de 0,63 pour A à 50/50 en moyenne.
3. **Le SDEdit ne règle pas les têtes : il les efface.**
   - Il rend la tête d'un seul tenant plus souvent (17 enfants sur 30, contre 1 sur 30), mais en la transformant en masse floue. Même à 100/0, la tête du chien perd son museau et ses oreilles : l'écart à la tête du parent triple (0,038 contre 0,013) et le contrôle tombe à 0,83.
   - C'est cohérent avec la passe visage mise en pause : `appendage_v1` ne sait pas dessiner une tête nette.
4. **Le nombre de morceaux ne discrimine rien.** Mesurée de la même façon, la tête des parents compte déjà 5,4 morceaux en moyenne (fines oreilles, bords de zone), contre 5,1 pour les enfants de la fusion directe. Je le garde dans le fichier de chiffres, mais je ne m'en sers pas comme critère.
5. **Le contrôle à 0/100 n'est pas parfait** (0,90, écart de 0,027). Le squelette de l'union diffère un peu de celui du parent B (articulations virtuelles, os de A ramenés à leur point d'attache). C'est le plancher de la mesure, pas un défaut de fusion.

**Ce que ça change pour les options.**

- L'option A (ancres de tête appariées) vise exactement les deux défauts. Une ancre interpolée déplace un trait au lieu de le faire clignoter, ce qui supprime la surface de seuil. Les ancres de la petite tête sont appariées à celles de la grande au lieu d'être noyées dedans. Objectifs pour A :
  - surface de seuil à 50/50 nettement sous 15 % ;
  - part de A à 50/50 proche de 0,5 ;
  - contrôle à 100/0 inchangé (0,945).
- L'option C (SDEdit masqué sur la tête) perd de son intérêt : le modèle de corps efface les traits du visage.

## 6. Résultats de l'option A : ancres de tête appariées (2026-11-11, commit 0f49f04, Kaggle)

**Ce qui a été fait** (`pipeline/head_blend.py`, `scripts/head_plates.py --anchors`) :

- **Les ancres.** Celles des os de tête de chaque parent sont amenées rigidement sur l'os de tête de l'enfant. Chaque ancre est appariée à la plus proche de l'autre tête, dans les deux sens, si bien qu'aucune tête ne perd de trait. L'enfant lit les ancres interpolées : positions, latents, et codes de ses articulations.
- **Un point de la tête** prend le maximum doux de deux termes, calculés parmi les mêmes 8 voisines que le décodeur :
  - ses voisines de tête, décodées depuis les ancres ;
  - ses voisines hors tête, prises dans chaque parent et mélangées comme dans la fusion directe.
- **Les repères des os de tête** sont recopiés des parents. Une articulation insérée par la fusion sur le cou ne change donc pas l'échelle de la tête.
- **Les contrôles sont exacts par construction.** À 100/0 et 0/100, l'enfant redonne le champ du parent, à 4·10⁻⁷ près.
- **Trois erreurs trouvées en chemin.** Chacune est couverte par un test :
  - décoder la tête seule faisait perdre la contribution du cou ;
  - le champ « sans tête » allait chercher d'autres voisines ;
  - le repère d'une feuille dépendait de l'articulation insérée.
- **Les changements du décodeur ne changent pas ses sorties.** `BoneFieldAE.neighbour_logits` expose le logit de chaque voisine, et `decode` accepte des repères donnés.

**Mesure** (6 couples × 5 poids, essai 14, mêmes réglages qu'en §5) :

| Poids du parent A | Part de A, fusion directe | Part de A, ancres | Écart à la tête la plus proche, directe / ancres |
|---|---|---|---|
| 100 % | 0,944 | 0,944 | 0,013 / 0,013 |
| 80 % | 0,833 | 0,745 | 0,047 / 0,073 |
| 50 % | 0,630 | **0,578** | 0,089 / 0,109 |
| 20 % | 0,335 | 0,344 | 0,094 / 0,098 |
| 0 % | 0,102 | 0,094 | 0,027 / 0,026 |

Corrélation entre le poids et la part de la tête : 0,927 avec les ancres, contre 0,922 en fusion directe. Contrôle : 0,925 contre 0,921.

**Lecture, couple par couple** (planche `build/kaggle_heads_anchors/out/heads_anchors/heads.png`) :

- **Chien × oiseau : la petite tête n'est plus avalée.** La part de l'oiseau passe de 0,18 à 0,27 à 50/50, et de 0,41 à 0,77 à 20/80. La tête est plus fermée, mais à 20/80 elle prend une forme de cuvette.
- **Girafe × poisson et rat × abeille : ce sont les meilleurs cas.** La tête à 50/50 est d'un seul tenant et mêle les deux parents (antennes de l'abeille sur une tête arrondie), là où la fusion directe déchirait.
- **Loup × fée : réussi à 50/50, raté à 20/80.** À 50/50, on obtient une tête de loup arrondie aux oreilles réduites. À 20/80, la tête gonfle en ballon : l'écart aux deux parents grandit (0,171 et 0,255), et la part de la fée tombe de 0,63 à 0,40.
- **Éléphant × crocodile et mouton × serpent de mer : pires.** La surface se froisse en replis internes (éléphant × crocodile à 50/50 et 20/80), ou forme des grumeaux (mouton × serpent de mer à 80/20, où l'écart au mouton double).

**Ce que j'en conclus.**

- **Le principe tient.** Avec une correspondance, les traits se rejoignent au lieu de se superposer, et la petite tête n'est plus noyée. Les contrôles restent exacts.
- **Mais l'interpolation brute sort le décodeur de ce qu'il connaît sur la moitié des couples :** replis, ballon, grumeaux. Trois causes probables, que je n'ai pas encore départagées :
  1. **Les latents interpolés.** Le décodeur n'a jamais vu de mélange de deux latents d'ancres.
  2. **L'appariement au plus proche.** Il est plusieurs-à-un : beaucoup d'ancres de la grande tête visent la même ancre de la petite, et l'enfant entasse des ancres au même endroit.
  3. **Les codes d'articulation moyennés.**
- **Prochain essai proposé, à faire tourner en une seule passe Kaggle avec trois variantes :**
  - (a) interpoler seulement les positions, chaque ancre gardant le latent de sa tête d'origine ;
  - (b) un appariement équilibré par transport optimal (une ancre ne reçoit pas plus que sa part) au lieu du plus proche ;
  - (c) le code de chaque articulation pris chez le parent le plus lourd plutôt que moyenné.

## 7. Résultats des variantes des ancres (2026-11-11, commit 6657024, Kaggle v9)

Il y a cinq versions des ancres :
- **base** : celle du §6 ;
- **(a) keep** : seules les positions sont interpolées, chaque ancre garde le latent de sa tête ;
- **(b) balanced** : l'appariement est équilibré ;
- **(c) heavier** : chaque articulation prend le code du parent le plus lourd ;
- **all** : (a), (b) et (c) réunies.

Elles sont mesurées sur les mêmes 6 couples × 5 poids que la fusion directe, en 2 h 20 de GPU. Les sorties sont dans `build/kaggle_heads_variants/out/heads_variants/` : `heads.json`, `heads.png` et `heads_heads.npz`.

| Méthode | Corrélation poids / part | Contrôle | Écart moyen \|part − poids\| à 20, 50, 80 % | Biais de la plus petite tête | Grumeaux (parents : 4,9) |
|---|---|---|---|---|---|
| directe | 0,922 | 0,921 | 0,123 | −0,104 | 4,8 |
| base | **0,927** | 0,925 | **0,121** | **−0,088** | 5,5 |
| (a) keep | 0,916 | 0,925 | 0,132 | −0,124 | 4,9 |
| (b) balanced | 0,920 | 0,925 | 0,125 | −0,092 | 5,1 |
| (c) heavier | 0,921 | 0,925 | 0,125 | −0,095 | 5,1 |
| all | 0,923 | 0,925 | 0,126 | −0,117 | 5,2 |

Le biais de la plus petite tête est sa part moins son poids, en moyenne. Une valeur négative veut dire qu'elle est sous-représentée. Les contrôles sont exacts partout : les variantes ne changent rien quand l'un des parents pèse 0.

**Couple par couple** (part du premier parent ; base → variante) :
- **Rat × abeille, (a) rend sa part au rat.** À 80/20, sa part passe de 0,63 à 0,84, et à 50/50 de 0,43 à 0,55. C'est la seule amélioration nette d'une variante.
- **(a) avale davantage la petite tête.** Au chien × oiseau à 50/50, la part de l'oiseau tombe de 0,27 à 0,23. Au mouton × serpent de mer à 80/20, la part du mouton tombe de 0,58 à 0,49.
- **(b) maximise la part de l'oiseau sans unifier la tête.** Au chien × oiseau à 20/80, l'oiseau atteint 0,80, mais la tête se coupe en 13 morceaux.
- **(c) ne se distingue pas de la base.**
- **Sur la planche, les cinq versions se ressemblent.** Les replis de l'éléphant × crocodile et les grumeaux du mouton × serpent de mer restent dans toutes les variantes, et la cuvette du chien × oiseau à 20/80 aussi.

**Un défaut que la base partage avec les variantes : la petite tête perd quand elle est la plus lourde.**
- Le mouton n'a que 843 points de tête, contre 12 104 pour le serpent de mer. À 80/20 pour le mouton, sa part vaut 0,79 en fusion directe, mais seulement 0,49 à 0,58 avec les ancres.
- L'enfant reçoit une paire par ancre de chaque tête, donc la grande tête, qui a beaucoup plus d'ancres, fournit la plupart des paires, quel que soit le poids. L'appariement équilibré répartit mieux les partenaires, mais ne change pas ce compte.

**Ce que j'en conclus.**
- **Aucune des trois causes supposées au §6 n'est la bonne.** Ni les latents mélangés, ni l'appariement plusieurs-à-un, ni les codes moyennés n'expliquent les replis et les grumeaux : les enlever ne les fait pas disparaître. La base reste la meilleure version, de peu.
- **Hypothèse restante 1 : la configuration d'ancres.** Le décodeur n'a jamais vu de configuration d'ancres interpolée. Le nombre et la densité des ancres changent, et leur disposition ne ressemble à aucune tête du jeu d'entraînement.
- **Hypothèse restante 2 : le nombre de paires par côté.** Le défaut du mouton vient de ce qu'aucun côté n'a un nombre de paires proportionnel à son poids.
- **Pistes, de la moins chère à la plus chère :**
  - (d) tirer pour l'enfant autant d'ancres qu'une tête en a, prises de chaque côté au prorata du poids. Le défaut du mouton devrait disparaître, et la densité rester celle d'une vraie tête.
  - (e) affiner le décodeur sur des configurations d'ancres interpolées entre deux têtes. Le décodeur apprendrait ces configurations au lieu de les découvrir à l'inférence.
  - Passer à la régénération de la tête seule (option B du §3).

## 8. Ancres comptées au poids, piste (d) (2026-11-12, commit 623e343, Kaggle v10)

Dans la piste (d), l'enfant reçoit autant d'ancres qu'une vraie tête, `round(w0·M0 + w1·M1)`, où M0 et M1 sont les nombres d'ancres des deux têtes. Chaque parent en fournit une part égale à son poids. Ces ancres sont réparties sur la tête par échantillonnage du point le plus éloigné (`pipeline.head_blend.weighted_pick`).

Deux variantes sont mesurées :
- **weighted** : la piste (d) avec l'appariement au plus proche ;
- **weighted_balanced** : la piste (d) avec l'appariement équilibré.

Les sorties sont dans `build/kaggle_heads_weighted/out/heads_weighted/`.

| Méthode | Corrélation poids / part | Contrôle | Écart \|part − poids\| | Biais de la plus petite tête | Grumeaux |
|---|---|---|---|---|---|
| directe | 0,922 | 0,921 | 0,123 | −0,105 | 4,7 |
| base | 0,926 | 0,925 | 0,121 | −0,089 | 5,6 |
| **weighted** | **0,944** | 0,925 | **0,109** | **−0,080** | 5,7 |
| weighted_balanced | 0,930 | 0,925 | 0,112 | −0,092 | 5,7 |

**Lecture :**
- **(d) est la première variante qui fait mieux que la base sur tous les chiffres de part.** Elle reste exacte aux contrôles.
- **Le meilleur gain est sur le loup × fée à 20/80 : le ballon disparaît.** La base produisait une tête gonflée, creuse en vue de face. Avec (d), la tête est compacte et la part de la fée passe de 0,40 à 0,56. Le plus grand des deux écarts aux têtes des parents tombe de 0,255 à 0,086.
- **Le mouton × serpent de mer n'est pas réglé.** À 80/20, la part du mouton reste à 0,60 (0,58 pour la base, 0,79 en fusion directe), et la tête reste en grumeaux. La « tête » du mouton n'est qu'une plaque de 843 points, et l'enfant à 80/20 est un volume bien plus gros que cette plaque. Le volume ne vient donc pas du nombre d'ancres. Il vient plutôt de ce que l'enfant décode autour de ces ancres : ses frames de tête et ses codes d'articulation, ou le terme des voisins hors de la tête. La zone de tête du mouton est elle-même douteuse.
- **L'appariement équilibré ne s'ajoute pas bien à (d).** Il fait moins bien que (d) seule, sauf au rat × abeille à 80/20, où la part du rat vaut 0,80 contre 0,68.
- **Les replis de l'éléphant × crocodile restent.**

**Ce que j'en conclus :**
- **(d) devient la version de référence des ancres.**
- **Restent deux défauts que le comptage n'explique pas :** les replis et grumeaux sur deux couples, et la petite tête lourde du mouton. Pour le mouton, il faut d'abord vérifier la zone de tête, avant d'accuser la méthode.
- **Prochaines étapes :** l'affinage du décodeur sur des ancres interpolées (piste e), ou la régénération de la tête seule (option B).

**Correction de la zone de tête du mouton (commit 13e4ec8).**
- **Le défaut.** Le mouton n'a pas de tête nommée : ses os portent des noms espagnols, `cuello` pour le cou et `joint14` pour la tête. Le noteur de têtes appris choisissait comme chaîne de tête une chaîne faite uniquement d'os d'appendices, qui pend sous le museau.
- **Ses conséquences.**
  - La « tête » du mouton se réduisait au bout du museau : 174 points sur 8 192 au lieu de 881. C'est la plaque de 843 points visible sur les planches.
  - Dans la fusion, la tête du mouton n'était pas appariée à celle du serpent de mer.
- **La correction.** `head_chain` écarte désormais les chaînes faites uniquement d'appendices quand le noteur a le choix. `own_head_top` remonte jusqu'au premier os propre au squelette.
- **Vérification.** L'appariement des 300 couples est inchangé (une tête : 246/289 sans les noms).
- **Ce qu'il reste à faire.** Les chiffres du mouton × serpent de mer aux §5 à §8 sont faux et doivent être remesurés.

## 9. Remesure sur 14 couples relus (2026-11-12, commit 24df861, Kaggle v11)

Les six couples des §5 à §8 ne suffisaient pas à départager les méthodes, et deux d'entre eux avaient une zone de tête fausse. Les zones de tête de 29 couples ont donc été relues à l'œil sur une planche (`scripts/head_zone_sheet.py`). Les 14 couples dont la tête est bien découpée chez les deux parents sont retenus : 5 couples choisis à la main (la girafe × poisson est écartée) et 9 couples d'animaux tirés au hasard. Les couples écartés sont listés, avec leur raison, dans `scripts/head_plates.EXCLUDED`. Le mouton × serpent de mer est mesuré avec sa zone corrigée.

Trois méthodes sont mesurées : la fusion directe, les ancres de base et les ancres comptées au poids (weighted). Chacune est mesurée sur 14 couples × 5 poids, soit 70 enfants, en 2 h 45 de GPU. Les sorties sont dans `build/kaggle_heads14/out/heads14/`.

| Méthode | Corrélation poids / part | Contrôle | Écart \|part − poids\| | Biais de la plus petite tête | Grumeaux (parents : 4,9) | Têtes d'un seul morceau |
|---|---|---|---|---|---|---|
| directe | 0,928 | 0,920 | 0,125 | **−0,058** | **4,5** | **8/70** |
| base | 0,932 | 0,924 | 0,133 | −0,066 | 4,8 | 7/70 |
| weighted | **0,941** | 0,924 | **0,124** | −0,062 | 4,8 | 5/70 |

Part moyenne du premier parent selon son poids (les contrôles plafonnent à 0,08 et 0,92) :

| Poids du premier parent | 0,2 | 0,5 | 0,8 |
|---|---|---|---|
| directe | 0,36 | 0,64 | **0,80** |
| base | 0,39 | 0,58 | 0,72 |
| weighted | 0,38 | 0,58 | 0,73 |

**Lecture :**
- **Sur 14 couples, l'avance de weighted sur la fusion directe disparaît presque.** Sa corrélation reste la meilleure (0,941 contre 0,928), mais l'écart moyen est le même (0,124 contre 0,125). Enfant par enfant, à 2 points près, weighted gagne 14 fois, la fusion directe 15 fois, et 13 sont à égalité. Le gain du §8 venait surtout du loup × fée.
- **Les ancres tirent la tête vers le milieu.** À 80/20, le parent lourd n'obtient que 0,73 de la tête avec les ancres, contre 0,80 en fusion directe. Les ancres répondent moins au poids aux extrémités, et plus régulièrement au milieu, d'où une corrélation meilleure mais un écart égal.
- **Le mouton × serpent de mer n'était pas qu'une erreur de zone.** Avec sa tête corrigée (3 106 points de tête au lieu de 843), la fusion directe donne une transition propre : part du mouton 0,84 à 80/20, une tête d'un ou deux morceaux. Les ancres restent à 0,63 et produisent une tête repliée en grumeaux à 80/20 et 50/50. Les deux têtes ont des formes très différentes (une tête lisse et ronde, une tête de dragon à cornes), et c'est là que les ancres plient.
- **La fusion directe reste la plus propre** : moins de grumeaux (4,5 contre 4,8) et plus de têtes d'un seul morceau.
- **Le chien × oiseau à 20/80 reste mauvais partout.** La tête de l'oiseau n'a que 581 points, en deux plaques, et aucune méthode n'en tire une tête.

**Ce que j'en conclus :**
- **Les ancres appariées ne battent pas nettement la fusion directe.** Elles gagnent sur la régularité de la réponse au poids, et perdent sur la propreté de la surface et aux poids extrêmes. Les §6 à §8 surestimaient leur gain, faute de couples.
- **weighted reste la meilleure version des ancres,** devant la base sur tous les chiffres.
- **Prochaines étapes possibles :**
  - garder la fusion directe par défaut et réserver weighted aux couples de têtes proches ;
  - affiner le décodeur sur des ancres interpolées (piste e), puisque les replis apparaissent quand la configuration d'ancres ne ressemble à aucune tête connue ;
  - passer à la régénération de la tête seule (option B).

## 10. Tête régénérée seule, SDEdit masqué (2026-12-09, commit f81882b, Kaggle v12)

Spécification : `docs/superpowers/specs/2026-12-09-tete-regeneree-design.md`.

**Ce qui a été fait :**
- On part de la fusion directe, sous-échantillonnée à 8 192 points. Seuls les points de la tête sont bruités à t0 (`head_mask`, avec ou sans une bande de 0,03 au cou), puis `appendage_v1` les redessine sur le squelette fusionné. À chaque pas, les points du corps sont remis sur leur chemin, et ils ressortent identiques au départ.
- Les mesures portent sur les 14 couples du §9 × 5 poids, soit 70 enfants par réglage, avec t0 ∈ {0,1 ; 0,2 ; 0,3 ; 0,5}.
- Le calcul a pris 1 h 35 de GPU. Les sorties sont dans `build/kaggle_heads_regen/out/heads_regen/`, et une planche réduite (4 couples, vue de profil) est dans `build/kaggle_heads_regen/compare.png`.
- **Corps inchangé :** le plus grand déplacement d'un point hors du masque vaut 0,0 pour tous les réglages. Cette valeur vérifie la tuyauterie, car le corps est remis en place par construction.

| Méthode | Corrélation poids / part | Contrôle | Écart \|part − poids\| | Biais de la plus petite tête | Grumeaux | Têtes d'un seul morceau |
|---|---|---|---|---|---|---|
| directe | **0,928** | **0,920** | **0,107** | −0,058 | 4,77 | 5/70 |
| SDEdit global 0,3 | 0,909 | 0,815 | 0,151 | −0,038 | 1,90 | 35/70 |
| tête seule 0,1, bande 0,03 | 0,877 | 0,752 | 0,178 | **−0,020** | **1,71** | **40/70** |
| tête seule 0,2, sans bande | 0,902 | 0,794 | 0,159 | −0,030 | 1,84 | 36/70 |
| tête seule 0,2, bande 0,03 | 0,903 | 0,792 | 0,159 | −0,028 | 1,94 | 33/70 |
| tête seule 0,3, bande 0,03 | 0,911 | 0,824 | 0,146 | −0,038 | 2,26 | 27/70 |
| tête seule 0,5, sans bande | 0,917 | 0,860 | 0,130 | −0,050 | 2,59 | 24/70 |

Pour t0 = 0,3 et 0,5, le réglage avec ou sans bande change peu les chiffres, et une seule des deux variantes est montrée. Part moyenne du premier parent selon son poids :

| Poids du premier parent | 1 | 0,8 | 0,5 | 0,2 | 0 |
|---|---|---|---|---|---|
| directe | 0,93 | 0,80 | 0,64 | 0,36 | 0,09 |
| tête seule 0,2, sans bande | 0,79 | 0,74 | 0,63 | 0,38 | 0,20 |

**Lecture :**
- **La règle chiffrée de la spécification est tout juste tenue.** À t0 = 0,2 sans bande, on obtient 36/70 têtes d'un seul morceau pour une corrélation de 0,902. À t0 = 0,1, on a plus de têtes d'un seul morceau (40/70), mais la corrélation tombe à 0,877.
- **Les têtes d'un seul morceau viennent surtout du flou.** Même à 100/0, où l'enfant est un seul parent, 8 têtes sur 14 deviennent d'un seul morceau, alors que les vraies têtes en comptent environ 5. Le contrôle tombe de 0,92 à 0,79 : le chien perd son museau et ses oreilles, comme au §5. Plus t0 est bas, plus la tête est soudée et moins elle ressemble aux parents.
- **La tête régénérée seule ressemble presque trait pour trait à la tête du SDEdit global à t0 voisin** (planche : lignes 2 et 3 de chaque couple). Le gain du masque est de garder le corps intact, pas d'obtenir une meilleure tête.
- **La petite tête est un peu moins avalée** (biais −0,03 contre −0,058), parce que la tête redessinée prend une forme moyenne.
- **La bande au cou ne change presque rien** (à 2 ou 3 têtes près, dans les deux sens).
- **Certaines têtes restent en deux morceaux.** C'est le cas de l'éléphant à 50/50 : la trompe reste détachée du crâne.
- **La référence a bougé d'un passage à l'autre.** La fusion directe donne ici 5/70 têtes d'un seul morceau, contre 8/70 au §9 avec le même code. Les écarts de 2 ou 3 têtes sont donc du bruit.

**Ce que j'en conclus :** le masque fait ce qu'on lui demande, une tête d'un seul tenant sans toucher au corps. Mais `appendage_v1` redessine une tête floue qui dépend moins des poids. La spécification acceptait une tête « un peu floue » : il reste à juger sur la planche si ce flou est acceptable.

**Décision (2026-12-09, après lecture de la planche) : la piste s'arrête ici.**
- **La tête régénérée est trop floue.** Elle est d'un seul morceau parce qu'elle est effacée, pas parce qu'elle mêle les deux parents. La règle chiffrée est tenue pour une mauvaise raison.
- **La fusion directe reste la méthode par défaut.**
- **Le SDEdit masqué reste disponible en option** (`head_plates.py --regenerate-head`, `CreatureFlowMatching.sample(regenerate=...)`). À t0 = 0,5, il soude un peu (24/70) en gardant un contrôle de 0,86.
- **Pas d'autre essai de fusion des têtes avant d'avoir un modèle qui dessine des visages nets.** Toutes les pistes butent sur le même dessinateur : `appendage_v1` efface les traits (§5, §10), et le modèle de tête dense est en pause. Le prochain levier est la netteté de surface ou la passe visage, pas la méthode de fusion.
