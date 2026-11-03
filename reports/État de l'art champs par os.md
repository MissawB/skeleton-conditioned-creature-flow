# État de l'art : ce qui manque aux champs par os, mesuré puis comparé à la littérature

Rapport du 3 novembre 2026, rédigé après les essais 1 à 9 de l'auto-encodeur de champs par os (branche `feat/bone-fields`). Il complète les trois rapports précédents :
- `État de l'art représentations nettes.md` (30 octobre), qui a fait choisir les champs par os ;
- `État de l'art appendices externes.md` (28 octobre) ;
- `État de l'art pistes d'amélioration.md` (2 novembre).

Ceux-là partaient des représentations. Celui-ci part des erreurs mesurées sur l'essai 8 et cherche, pour chacune, ce que la littérature a déjà essayé.

## En bref

- **Le résidu est concentré.** 10 créatures sur 60 portent 80 % des points lointains perdus. Sur la médiane par créature, l'essai 8 tient déjà les objectifs : lost 0.107, lost_far 0.087.
- **Ces 10 créatures relèvent de deux familles, ni l'une ni l'autre « fine ».** D'un côté, de grands volumes loin de tout os : corps en boule, grosses têtes de personnages. De l'autre, des nappes de cartes : fourrure, plumes, feuillage modélisés en plans. Les nageoires et les épines, qui ont guidé les essais 5 à 9, ne pèsent presque rien dans le score.
- **Notre modèle ne place des latents qu'aux os.** C'est le schéma de NASA et COAP, conçus pour des humains, où toute la surface reste à quelques centimètres d'un os. Les méthodes qui gèrent des formes libres placent leurs latents là où se trouve la surface (3DILG, Mosaic-SDF) ou sur l'axe médian du volume (GEM3D). Elles laissent aussi la requête choisir ses latents par attention, plutôt que de les mélanger par plus proches voisins (3DShape2VecSet).
- **Le levier « tirer plus souvent les appendices » est épuisé** (essai 9). La littérature propose plutôt un tirage guidé par l'erreur : on suréchantillonne les requêtes que le modèle se trompe à classer (Curriculum DeepSDF). Ce tirage aide précisément les structures minces.
- **Recommandation, par ordre :**
  1. sauvegarder les scores par créature et séparer les créatures à cartes (gratuit) ;
  2. renforcer l'encodeur (peu cher, il est le maillon le plus faible) ;
  3. tirer les requêtes selon l'erreur ;
  4. ajouter des latents ancrés à la surface, rattachés aux os (le vrai changement d'architecture, réservé à l'essai qui suit si les trois premiers ne suffisent pas).

## 1. Où en est le modèle

Scores de validation (60 créatures, mêmes tirages pour tous) :

| Essai | Changement | out>0.02 | out>0.05 | lost | lost_far |
|---|---|---|---|---|---|
| 5 | cache « shell » | 0.379 | 0.089 | 0.247 | 0.519 |
| 6 | codes informés par les voisins (COAP) | 0.370 | 0.040 | 0.240 | 0.464 |
| 7 | suréchantillonnage des appendices ×4 | 0.301 | 0.023 | 0.208 | 0.398 |
| **8** | **80 époques** | **0.273** | 0.029 | **0.182** | **0.365** |
| 9 | suréchantillonnage ×8 | 0.278 | 0.018 | 0.186 | 0.359 |
| appendage_v1 | (modèle de points actuel) | 0.595 | 0.157 | 0.246 | 0.289 |
| plafond | (occupation exacte, même extraction) | 0.070 | 0 | 0.064 | 0.119 |
| objectif | | < 0.25 | | < 0.18 | ≤ 0.26 |

La bce d'entraînement de l'essai 8 ne bouge plus entre les époques 70 et 80 (0.389 puis 0.391), et elle reste au-dessus de celle de validation. Le modèle est donc limité par sa forme, pas par la durée d'entraînement.

## 2. Diagnostic mesuré sur l'essai 8

Les mesures ci-dessous utilisent les nuages déjà produits (`data/cache/haze/fields_trial8_val.npz`) et ne demandent aucun entraînement.

**Les pertes croissent avec la distance à l'os.** Ici, « os » désigne le squelette étendu, appendices compris.

| Distance de la vraie surface à l'os le plus proche | Part des points | Part perdue |
|---|---|---|
| 0 – 0.05 | 21 % | 13 % |
| 0.05 – 0.10 | 36 % | 15 % |
| 0.10 – 0.15 | 25 % | 17 % |
| 0.15 – 0.25 | 16 % | 27 % |
| 0.25 – 0.35 | 1.5 % | 54 % |
| au-delà de 0.35 | 0.8 % | 91 % |

Le décodeur pousse vers l'extérieur toute requête au-delà de 0.35 de ses os (constante `FAR` de `models/bone_fields.py`). Ce plafond coûte au plus 0.8 % des points, il n'est donc pas la cause principale. En revanche, 23 % des points « lointains » de la métrique sont encore à plus de 0.15 de tout os.

**Les pertes se concentrent sur peu de créatures.** Les 10 pires créatures portent 80 % des points lointains perdus. Toutes ont un squelette principal de quelques articulations, complété par 13 à 48 os d'appendices. La planche `docs/axl/fields_trial8_worst.png` (squelette étendu en rouge) en montre six, qui se rangent en deux familles :
1. **Grands volumes loin des os.** Exemples : 6c305cf7, 8afe1744, et les grosses têtes de 75dc8adc et a1056611. La silhouette générée est juste, mais la surface est décalée ou bosselée de plus de 0.03 : la forme est presque là, mais pas à sa place.
2. **Nappes de cartes.** Exemples : b7540e85, 6da289b9. La vraie surface est un nuage de plans minces (fourrure, plumes, feuillage). Le modèle en fait un volume plein. Même un modèle parfait sur les autres créatures perdrait ici beaucoup de points, et il est discutable de vouloir reproduire ces cartes.

**Conséquence :** les nageoires et les épines restent visibles sur les planches, mais leur poids dans lost_far est faible. Les essais 5 à 9 visaient une erreur visible, pas l'erreur qui domine la mesure.

## 3. Composer des champs par os : ce que font les modèles articulés

- **NASA** (Deng et al., ECCV 2020) décompose un corps en fonctions d'indicatrice par partie. Chaque partie est classée dans son repère et les parties sont combinées par un maximum. Notre maximum doux (logsumexp sur les k os les plus proches) en descend directement.
- **LEAP** (Mihajlovic et al., CVPR 2021) passe plutôt par un espace canonique, avec un skinning inverse appris et un champ unique.
- **PTF** (Wang et al., CVPR 2021) apprend une transformation par partie et prédit, pour chaque point, sa partie et son occupation ; le modèle par morceaux compte 24 parties.
- **COAP** (Mihajlovic et al., CVPR 2022) est le plus proche de nous, et c'est lui que l'essai 6 a imité. Chaque partie est échantillonnée avec 1000 points, encodée en un code de 128 dimensions par un MLP de huit couches avec connexions résiduelles, et l'encodeur d'une partie voit aussi ses voisines.

**Écart avec nous :**
- Notre encodeur n'a que trois couches, sans connexions résiduelles. Il lit des coordonnées brutes, sans Fourier quand `tokens=0`, puis applique un maximum global : un PointNet minimal.
- COAP a cette capacité pour des humains, dont la surface ne s'éloigne jamais beaucoup des os.
- Nos créatures ont des parties de plusieurs dixièmes d'unité qui dépendent d'un seul os. Le code d'un tel os doit décrire un grand morceau de surface, à partir d'un encodeur moins riche que celui de COAP.

**Neural Parts** (Paschalidou et al., CVPR 2021) déforme une sphère par partie avec un réseau inversible. Le papier rapporte 67.3 % d'IoU sur D-FAUST avec 5 primitives, là où CvxNet en demande 50 pour 62 %. Le principe est le même : des parties expressives plutôt que nombreuses.

## 4. Où placer les latents

C'est la question centrale pour la famille « grands volumes ».

- **ONet** utilise un code global unique, et produit une géométrie trop lisse. **Convolutional Occupancy Networks** (Peng et al., ECCV 2020) passe à une grille de traits, interpolée en chaque requête, plus un U-Net pour le contexte global. Le trait dépend alors de la position de la requête, pas seulement de l'objet.
- **3DILG** (Zhang et al., NeurIPS 2022) place ses latents à des positions irrégulières, près de la surface, et interpole par plus proches voisins. Le principe est le même que nos codes par os, mais positionnés là où est la surface plutôt que sur le squelette.
- **3DShape2VecSet** (Zhang et al., SIGGRAPH 2023) remplace l'interpolation par plus proches voisins par une attention croisée de la requête vers un ensemble de latents. Le papier note que les grilles irrégulières réduisent bien la taille du latent, mais laissent encore beaucoup de marge.
- **Mosaic-SDF** (Yariv et al., CVPR 2024) représente une forme par 1024 petites grilles locales, chacune avec son centre et son échelle, réparties près de la frontière, puis les génère par flow matching. C'est la même famille de générateur que le nôtre.
- **GEM3D** (Petrov et al., SIGGRAPH 2024) est le plus proche de notre idée de « forme portée par le squelette ». Un modèle de diffusion génère d'abord un squelette médial (des centres de sphères maximales), puis un latent par élément médial, conditionné sur sa position. Une fonction implicite pilotée par ce squelette en tire la surface. Le papier montre aussi la génération de surfaces à partir de squelettes fournis par l'utilisateur.

**Ce que cela dit pour nous :**
- Un os d'animation n'est pas un squelette médial. Une tête en boule n'a qu'un ou deux os, mais son axe médial est une boule entière.
- Les méthodes qui réussissent sur des formes libres ancrent des latents là où est la matière : surface ou axe médial.
- La piste qui garde nos principes (pas de code global, forme portée par le squelette, chimères par os) consiste à donner à chaque os quelques latents ancrés, avec une position relative dans son repère. Ces latents seraient placés par tirage du point le plus éloigné (FPS) sur les points que l'os possède. C'est la version 3DILG ou Mosaic-SDF de nos codes. Elle diffère de l'essai 3 (8 jetons appris par os, sans position, lus par attention), qui n'avait pas fait mieux. Mais cet essai datait d'avant la correction des étiquettes et de la perte équilibrée : sa conclusion ne vaut plus forcément.

## 5. Conditionner le décodeur

Notre décodeur concatène (Fourier de la position locale, distance à l'os, code) avant un MLP.

- **« Attention Beats Concatenation for Conditioning Neural Fields »** (Rebain et al., 2022) compare concaténation, hyper-réseaux et attention, sur des signaux 2D, 3D et 4D. L'attention l'emporte dès que le conditionnement est de grande dimension. Les auteurs notent aussi qu'avec FiLM, le conditionnement ne peut pas varier dans l'espace, alors qu'avec l'attention, il dépend de la position encodée.
- **Gromniak et al. (ICANN 2023)** trouvent le même classement en segmentation 2D : l'attention croisée l'emporte nettement.

Ce n'est pas notre goulot principal tant que chaque os n'a qu'un code. Cela devient le choix naturel si on passe à plusieurs latents ancrés par os (section 4).

## 6. Fréquences et repères locaux

- **Le biais spectral** (Tancik et al., NeurIPS 2020) empêche un MLP sur coordonnées brutes d'apprendre les hautes fréquences. Les traits de Fourier le corrigent, à condition que l'échelle soit adaptée : trop basse, le modèle lisse ; trop haute, il sur-apprend.
- **Chez nous**, les coordonnées locales sont divisées par la longueur de l'os (au moins 0.05), puis passent par 6 octaves de Fourier, soit une période minimale de 1/16 de la longueur de l'os.
  - Pour un os long de 0.3, le décodeur résout donc environ 0.02. C'est l'ordre de grandeur d'une nappe épaissie à 2 × 0.008.
  - Pour un os court portant un grand volume, les requêtes utiles tombent à plusieurs longueurs d'os de l'origine, une zone que le réseau voit peu.
- **L'encodeur, lui, n'a pas de traits de Fourier** quand `tokens=0`.

Une mesure simple tranchera : la part de points perdus en fonction du rapport entre la distance à l'os et la longueur de l'os.

## 7. Échantillonnage et pertes

- **Dora** (Chen et al., CVPR 2025) introduit un échantillonnage des arêtes vives pour l'encodeur des VAE 3D. Avec un tirage uniforme, les détails saillants se perdent même quand on augmente la densité. Dora-VAE reconstruit aussi bien que XCube-VAE avec un latent au moins 8 fois plus petit (1 280 codes contre 10 000), sur le banc d'essai de ses auteurs.
- **Hunyuan3D 2.0 et 2.1** tirent environ 50 % des points de surface uniformément, et 50 % près des zones de forte courbure. Les requêtes du SDF sont réparties à parts égales entre l'abord de la surface et le cube entier.
- **Curriculum DeepSDF** (Duan et al., ECCV 2020) repère les requêtes « difficiles » (signe faux) et « semi-difficiles » (signe juste mais près de la frontière). Leur poids augmente au fil de l'entraînement, et celui des requêtes faciles diminue. Selon l'ablation des auteurs, ce tirage par difficulté aide surtout les lampes et les avions, catégories riches en structures fines et élancées. Ne pondérer que les requêtes difficiles, sans les semi-difficiles, fait chuter les résultats.

**Pour nous :** l'essai 9 montre qu'un tirage fixé à l'avance, par type de point, sature. Le tirage guidé par l'erreur cible automatiquement ce que le modèle rate, que ce soit une tête en boule ou une nageoire. Il ne demande ni nouveau cache, ni nouvelle architecture.

## 8. Nappes, surfaces ouvertes et données

- **Le choix de représentation.**
  - **3PSDF** (Chen et al., CVPR 2022) ajoute un troisième signe, « nul », pour représenter les surfaces ouvertes, au prix de facettes allongées quand une cellule contient un bord saillant.
  - **Les champs de distance non signée** représentent les nappes sans les épaissir, mais leur extraction reste fragile : VoroUDF (2026) décrit les méthodes à pseudo-signes comme instables près des zones fines, et DCUDF garde une double couche sur les surfaces non manifold.
  - **Les grands générateurs récents** (Sparc3D, NeurIPS 2025, comme CLAY ou TRELLIS avant lui) convertissent les maillages bruts en surfaces étanches avant d'apprendre. C'est l'équivalent de notre épaississement à τ = 0.008 et du cache « shell ».
  - **Conclusion :** notre choix est celui de l'état de l'art. Changer de représentation coûterait cher pour un gain incertain.
- **Les cartes de fourrure ou de feuillage sont un problème de données.** Objaverse++ (2025) montre qu'un sous-ensemble filtré sur la qualité donne de meilleurs modèles d'image vers 3D que le jeu complet. Je n'ai pas trouvé de méthode publiée qui détecte spécifiquement les cartes alpha. En revanche, une heuristique simple suffirait : une forte proportion de faces sans épaisseur, regroupées en de nombreux petits plans. On pourrait signaler ces créatures, puis les sortir de la métrique ou les compter à part.

## 9. Génération guidée par squelette : où se situe le projet

- **SKDream** (CVPR 2025) génère du multivue puis de la 3D à partir de squelettes arbitraires. Il s'appuie sur Objaverse-SK, 24 000 maillages avec squelettes clairsemés, répartis entre animaux, formes humaines et plantes.
- **AniGen** (avril 2026) co-génère forme, squelette et poids de skinning à partir d'une image. Ses auteurs jugent le rigging a posteriori fragile.
- **C3DAG** (2024) guide la génération d'animaux par une pose 3D. Il construit un maillage initial à partir du squelette, car SMAL couvre trop peu d'espèces.
- **3D-Fauna** (Li et al., CVPR 2024) apprend un modèle déformable commun à plus de 100 espèces de quadrupèdes, à partir d'images seules. Il suppose un squelette commun, et ses auteurs reconnaissent que cette hypothèse ne tient pas pour beaucoup d'animaux.
- **Muses** (CVPR 2026) compose des créatures fantastiques, sans entraînement, guidé par le squelette.

Aucun de ces travaux ne combine des champs locaux par os, des squelettes de topologies libres et un générateur latent par os. GEM3D est le plus proche sur la représentation, mais son squelette est médial, pas un squelette d'animation.

## Ce que j'en conclus (avis du rédacteur)

| Ordre | Piste | Cible | Coût | Test qui tranche |
|---|---|---|---|---|
| 1 | **Scores par créature sauvegardés, créatures à cartes signalées et comptées à part** | Lire la métrique sans le bruit des cartes | Faible, sans entraînement | lost_far avec et sans les créatures à cartes ; se fixer un objectif sur les deux |
| 2 | **Encodeur à la COAP** : 6 à 8 couches avec connexions résiduelles, traits de Fourier en entrée | Sous-apprentissage, grands volumes portés par peu d'os | Faible (une option du modèle, environ 2 h 30 sur Kaggle) | La bce d'entraînement décroche de 0.39, lost_far baisse sur les 10 pires |
| 3 | **Tirage des requêtes guidé par l'erreur** (Curriculum DeepSDF), en remplacement du suréchantillonnage fixe | Ce que le modèle rate, quel que soit son type | Moyen (une passe de scoring des requêtes par créature et par époque, ou un tampon d'erreurs) | lost et lost_far baissent sans nouveau cache |
| 4 | **Latents ancrés par os** : quelques latents positionnés par FPS sur les points de l'os, lus par attention croisée (3DILG, 3DShape2VecSet, Mosaic-SDF) | Grands volumes loin des os | Élevé (architecture, puis générateur à adapter) | Les 10 pires créatures passent sous lost_far 0.4 |
| — | Repères locaux normalisés autrement que par la longueur de l'os | Os courts portant de grands volumes | Faible | À décider après la mesure de la section 6 |
| — | UDF ou 3PSDF à la place de l'occupation épaissie | Nappes | Élevé, gain incertain | Non recommandé aujourd'hui |

Ma recommandation est de faire les pistes 1 et 2 ensemble. La piste 1 est une analyse sans GPU. La piste 2 ne change qu'une option du modèle et teste l'hypothèse la moins chère : un encodeur trop pauvre. Elle remplace la hausse de capacité du décodeur que je proposais avant ce rapport : le diagnostic montre que les erreurs viennent de grandes surfaces décrites par un seul code, et c'est l'encodeur qui fabrique ce code. La piste 4 est la plus prometteuse, mais elle touche aussi le futur générateur. Elle ne vaut le coût que si les pistes 2 et 3 laissent les grands volumes de côté.

## Sources

- Deng et al., *NASA: Neural Articulated Shape Approximation*, ECCV 2020 — https://arxiv.org/abs/1912.03207
- Mihajlovic et al., *LEAP: Learning Articulated Occupancy of People*, CVPR 2021 — https://openaccess.thecvf.com/content/CVPR2021/papers/Mihajlovic_LEAP_Learning_Articulated_Occupancy_of_People_CVPR_2021_paper.pdf
- Wang, Geiger, Tang, *Locally Aware Piecewise Transformation Fields for 3D Human Mesh Registration*, CVPR 2021 — https://arxiv.org/abs/2104.08160
- Mihajlovic et al., *COAP: Compositional Articulated Occupancy of People*, CVPR 2022 — https://openaccess.thecvf.com/content/CVPR2022/html/Mihajlovic_COAP_Compositional_Articulated_Occupancy_of_People_CVPR_2022_paper.html ; supplément : https://openaccess.thecvf.com/content/CVPR2022/supplemental/Mihajlovic_COAP_Compositional_Articulated_CVPR_2022_supplemental.pdf
- Paschalidou et al., *Neural Parts*, CVPR 2021 — https://arxiv.org/abs/2103.10429
- Peng et al., *Convolutional Occupancy Networks*, ECCV 2020 — https://arxiv.org/abs/2003.04618
- Zhang et al., *3DILG: Irregular Latent Grids for 3D Generative Modeling*, NeurIPS 2022 — https://arxiv.org/abs/2205.13914
- Zhang et al., *3DShape2VecSet*, SIGGRAPH 2023 — https://arxiv.org/abs/2301.11445
- Yariv et al., *Mosaic-SDF for 3D Generative Models*, CVPR 2024 — https://openaccess.thecvf.com/content/CVPR2024/html/Yariv_Mosaic-SDF_for_3D_Generative_Models_CVPR_2024_paper.html
- Petrov et al., *GEM3D: GEnerative Medial Abstractions for 3D Shape Synthesis*, SIGGRAPH 2024 — https://arxiv.org/abs/2402.16994
- Rebain et al., *Attention Beats Concatenation for Conditioning Neural Fields*, 2022 — https://arxiv.org/abs/2209.10684
- Gromniak, Magg, Wermter, *Neural Field Conditioning Strategies for 2D Semantic Segmentation*, ICANN 2023 — https://arxiv.org/abs/2304.14371
- Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*, NeurIPS 2020 — https://arxiv.org/abs/2006.10739
- Chen et al., *Dora: Sampling and Benchmarking for 3D Shape Variational Auto-Encoders*, CVPR 2025 — https://arxiv.org/abs/2412.17808
- *Hunyuan3D 2.0*, 2025 — https://arxiv.org/abs/2501.12202 ; *Hunyuan3D 2.1*, 2025 — https://arxiv.org/abs/2506.15442
- *TripoSG*, 2025 — https://arxiv.org/abs/2502.06608
- Duan et al., *Curriculum DeepSDF*, ECCV 2020 — https://arxiv.org/abs/2003.08593
- Chen et al., *3PSDF: Three-Pole Signed Distance Function*, CVPR 2022 — https://arxiv.org/abs/2205.15572
- *Robust Zero Level-Set Extraction from Unsigned Distance Fields Based on Double Covering* (DCUDF), 2023 — https://arxiv.org/abs/2310.03431
- *VoroUDF: Meshing Unsigned Distance Fields with Voronoi Optimization*, 2026 — https://arxiv.org/abs/2602.02907
- Li et al., *Sparc3D*, NeurIPS 2025 — https://arxiv.org/abs/2505.14521
- *Objaverse++: Curated 3D Object Dataset with Quality Annotations*, 2025 — https://arxiv.org/abs/2504.07334
- Xu et al., *SKDream*, CVPR 2025 — https://openaccess.thecvf.com/content/CVPR2025/supplemental/Xu_SKDream_Controllable_Multi-view_CVPR_2025_supplemental.pdf
- *AniGen: Unified S³ Fields for Animatable 3D Asset Generation*, 2026 — https://arxiv.org/abs/2604.08746
- *C3DAG: Controlled 3D Animal Generation using 3D pose guidance*, 2024 — https://arxiv.org/abs/2406.07742
- Li et al., *Learning the 3D Fauna of the Web*, CVPR 2024 — https://openaccess.thecvf.com/content/CVPR2024/html/Li_Learning_the_3D_Fauna_of_the_Web_CVPR_2024_paper.html
- Lu et al., *Muses*, CVPR 2026 — https://openaccess.thecvf.com/content/CVPR2026/html/Lu_Muses_Designing_Composing_Generating_Nonexistent_Fantasy_3D_Creatures_without_Training_CVPR_2026_paper.html
