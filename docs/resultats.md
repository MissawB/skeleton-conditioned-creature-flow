# Méthode et résultats détaillés

Ce document rassemble la formulation, les ablations et les mesures qui ne tiennent pas dans le [README](../README.md). Tous les chiffres concernent les quadrupèdes procéduraux (étape 1), sauf la section Articulation-XL.

**Sommaire** : [Formulation](#-formulation-mathématique) · [Conditionnement](#-conditionnement-par-le-squelette) · [Résultats et ablations](#-résultats) · [Articulation-XL](#-données-articulation-xl-en-cours) · [Limites](#️-limites)

---

## 📐 Formulation Mathématique

### 1. Interpolation par Transport Optimal
Pour $x_0 \sim \mathcal{N}(0, I)$ et $x_1 \sim p_{\text{data}}(x \mid S)$ :
$$x_t = (1 - t) x_0 + t x_1, \quad t \in [0, 1]$$
$$u_t(x_t \mid x_0, x_1) = \frac{dx_t}{dt} = x_1 - x_0$$

Le couplage entre $x_0$ et $x_1$ est un **transport optimal par forme** : pour chaque créature, les 2048 points de bruit sont appariés aux 2048 points de surface par une affectation exacte (algorithme hongrois, coût $\|x_0 - x_1\|^2$), dans l'esprit du couplage OT par mini-batch de Tong et al. (2023), mais à l'intérieur d'un nuage. Huit tirages de bruit apparié par forme sont précalculés une fois (`ot_noise_per_sample: 8`, environ 30 min de CPU, puis en cache).

### 2. Objectif d'Apprentissage
$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, x_0, (x_1, S)} \left[ \| v_\theta(x_t, t, S) - (x_1 - x_0) \|^2 \right]$$

Avec un couplage indépendant, chaque point de bruit est associé à un point de surface tiré au hasard : la cible $x_1 - x_0$ a une variance irréductible énorme (loss d'environ 1.3 même quand le modèle reproduit bien les formes), et le détail de surface n'en représente qu'une infime partie. L'appariement OT rend la cible presque déterministe (loss d'environ 0.013), ce qui affine la surface (voir [Couplage OT](#couplage-ot-par-forme)).

### 3. Solveurs ODE d'Inférence
- **Euler** : $x_{t + \Delta t} = x_t + \Delta t \cdot v_\theta(x_t, t, S)$
- **Heun (ordre 2)** : prédiction-correction, deux évaluations du réseau par pas.

Avec le couplage OT, Euler en 10 pas (défaut) vaut Heun en 20 pas pour quatre fois moins d'évaluations du réseau.

---

## 🦴 Conditionnement par le Squelette

Chaque point interroge les 35 articulations encodées par un Transformer sur le squelette. Le score d'attention de la tête $h$ reçoit un biais de distance :

$$\text{score}_{h}(i, k) = \frac{q_i \cdot k_k}{\sqrt{d}} - \lambda_h \, \| \hat{x}_{1,i} - J_k \|^2, \qquad \lambda_h = \lambda_0 \cdot 2^h$$

- **Multi-échelle** : avec $\lambda_0 = 2$ (`spatial_distance_scale` dans la config), les 8 têtes couvrent des échelles de 2 à 256, de l'attention presque globale à l'attention très locale. Les $\lambda_h$ sont paramétrés en log et apprenables, mais en pratique ils restent proches de leur initialisation.
- **Estimation de la forme finale** : la distance est calculée sur une estimation $\hat{x}_1 = x_t + (1-t)\,\hat{v}$ affinée après chaque bloc par une tête linéaire initialisée à zéro, plutôt que sur $x_t$, qui n'est que du bruit au début de la trajectoire.

---

## 📊 Résultats

Modèle de 10,4 M de paramètres entraîné 180 époques sur 500 créatures (100 par famille), soit environ 32 min sur une RTX 4060 Laptop en précision mixte bf16 (`mixed_precision`, 3,6 Go ; environ 1 h 35 et 5,3 Go en fp32, pour la même qualité). Les ablations ci-dessous, jusqu'à la section sur la durée d'entraînement, ont été faites à 30 époques en fp32. La génération utilise une moyenne mobile exponentielle des poids (EMA, décroissance 0.995, soit un horizon d'environ 6 époques) plutôt que leur dernier état.

**Protocole** (`scripts/evaluate_families.py`) : 40 squelettes jamais vus (8 par famille, seed disjointe de l'entraînement). Chaque créature générée est attribuée à la famille dont les 8 formes réelles de référence sont en moyenne les plus proches en Chamfer Distance.

| Variante | Biais de distance | Position utilisée | Famille reconnue | CD vers sa famille |
|---|---|---|---|---|
| Biais fixe (version initiale) | $\lambda = 1.5$ | $x_t$ | 16/40 (40 %) | 0.0060 |
| Estimation $\hat{x}_1$ seule | $\lambda = 1.5$ | $\hat{x}_1$ | 10/40 (25 %) | 0.0076 |
| Multi-échelle seul | $2 \to 256$ | $x_t$ | 31/40 (78 %) | 0.0031 |
| Multi-échelle + $\hat{x}_1$, sans EMA (3 seeds) | $2 \to 256$ | $\hat{x}_1$ | 89 % (82 à 92 %) | 0.0028 |
| **Modèle retenu** : idem + EMA (3 seeds) | $2 \to 256$ | $\hat{x}_1$ | **92 %** (90 à 95 %) | **0.0027** |

À titre de repère, la Chamfer Distance entre deux créatures réelles d'une même famille va de 0.0005 à 0.0012 (0.0007 en moyenne), et celle d'un modèle non entraîné d'environ 1.9.

**Lecture de l'ablation** : le biais multi-échelle explique l'essentiel du gain. Avec un $\lambda$ unique et faible, le biais est presque plat à l'échelle des créatures et le modèle produit un « quadrupède moyen ». L'estimation $\hat{x}_1$ n'apporte rien seule. Combinée au multi-échelle, elle semble ajouter environ 10 points (78 % sur un run, contre 82 à 92 % sur trois runs du modèle final) ; les variantes intermédiaires n'ont qu'un run chacune, donc ce gain reste à confirmer.

**EMA** : sur 3 runs, les poids moyennés donnent 95 / 90 / 92 %, contre 85 / 82 / 92 % pour le dernier état des poids des mêmes runs. Le gain est modeste (+6 points en moyenne) et réduit surtout les mauvais runs ; la précision des formes ne change pas.

### Ce que le squelette doit montrer

Le modèle ne voit que le squelette. Les bovidés et les équidés se distinguaient surtout par l'épaisseur du corps, qu'aucune articulation n'encodait : le modèle générait des bovidés presque aussi fins que des équidés (rayon médian du torse 0.187, contre 0.238 pour les vraies formes), et la moitié étaient reconnus comme équidés. Les deux dernières versions du générateur corrigent les données, pas le modèle :

| Générateur | Changement | Famille reconnue (3 seeds) | Bovidés | CD vers sa famille |
|---|---|---|---|---|
| v2 | (modèle retenu ci-dessus) | 92 % (90 à 95 %) | 17/24 | 0.0027 |
| v3 | pattes posées sur un même sol | 90 % (90 / 90 / 90) | 13/24 | 0.0026 à 0.0027 |
| **v4** | écartement des pattes proportionnel à l'épaisseur du corps ; cou des bovidés incliné à 20° (49° pour les autres) | **100 %** (40/40 sur chaque seed) | **24/24** | **0.0026 à 0.0028** |

Sur les vraies formes, l'écart de Chamfer entre un bovidé et la famille la plus proche passe de 0.0020 à 0.0044 : il dépasse maintenant l'erreur du modèle (0.0027), alors qu'il était en dessous. Les autres familles ne perdent rien. Doubler les données (200 formes par famille, générateur v3, un run) réduit la CD à 0.0019 mais laisse 3 bovidés sur 8 confondus : la quantité de données affine les formes, elle ne remplace pas une information absente du squelette.

### Échelle des coordonnées

Les créatures sont normalisées dans la boule unité, donc leurs points ont un écart-type d'environ 0.25, alors que le bruit de départ a un écart-type de 1. Le modèle passe ainsi l'essentiel de la trajectoire à contracter le nuage, et les surfaces générées sont épaisses : les points s'écartent de la surface réelle d'environ 0.013 en médiane (0.0004 sur les vraies formes), avec un biais vers l'extérieur. Avec `data_scale: 4` (config), les points et les articulations sont multipliés par 4 à l'intérieur du flow puis divisés à la sortie (le biais de distance est corrigé de $1/4^2$), ce qui rapproche l'échelle des données de celle du bruit, à la manière du $\sigma_{data}$ d'EDM.

En plus de la reconnaissance de famille, la qualité est mesurée par les métriques standard de génération de nuages de points (`scripts/evaluate_generation.py`, PointFlow) : MMD-CD (fidélité, plus bas est mieux), COV-CD (couverture des formes réelles, plus haut est mieux) et 1-NNA-CD (50 % si générées et réelles sont indiscernables, 100 % si elles se séparent parfaitement). S'y ajoute l'écart à la surface : la distance signée de chaque point à la surface du cylindre d'os le plus proche, calculée à partir du squelette.

| Moyenne sur 3 seeds (générateur v4) | `data_scale: 1` | **`data_scale: 4`** |
|---|---|---|
| Écart médian à la surface | 0.0129 | **0.0092** |
| Points à plus de 30 % du rayon hors de la surface | 15.9 % | **8.8 %** |
| Famille reconnue | 100 % | **100 %** |
| CD vers sa famille | 0.0026 à 0.0028 | **0.0016 à 0.0017** |
| MMD-CD | 0.00224 | **0.00154** |
| COV-CD | 48 % | **51 %** |
| 1-NNA-CD | 98.4 % | **96.3 %** |

Les trois seeds à l'échelle 4 font mieux que la meilleure seed à l'échelle 1 sur chaque mesure. Pousser l'échelle à 8 (un run) dégrade le résultat par rapport à 4 (MMD 0.00176, 1-NNA 98.8 %).

### Durée d'entraînement

Même à l'échelle 4, la surface restait floue. Le diagnostic écarte l'intégration (20 ou 100 pas de Heun donnent le même écart, 0.0096 contre 0.0095) et l'encodage des coordonnées : des Fourier features sur l'entrée (`fourier_octaves`, Tancik et al. 2020, 6 ou 10 octaves) dégradent légèrement le résultat (écart 0.0107, MMD 0.0018). En revanche, les formes s'améliorent à chaque palier d'entraînement (écart 0.0158, 0.0121 puis 0.0096 aux époques 10, 20 et 30) alors que la loss ne bouge presque plus (1.30 à 1.29) : le modèle à 30 époques était sous-entraîné, et la loss ne le montrait pas.

| Moyenne sur 3 seeds (générateur v4, `data_scale: 4`) | 30 époques | **90 époques** |
|---|---|---|
| Écart médian à la surface | 0.0090 | **0.0051** |
| Points à plus de 30 % du rayon hors de la surface | 8.8 % | **2.2 %** |
| Famille reconnue | 100 % | **100 %** |
| CD vers sa famille | 0.0016 à 0.0017 | **0.0010 à 0.0011** |
| MMD-CD | 0.00150 | **0.00098** |
| COV-CD | 50 % | **56 %** |
| 1-NNA-CD | 99.6 % | 53.6 % (51.2 à 57.5 %) |
| &nbsp;&nbsp;dont générées bien classées | 99 % | 7 % (2 à 15 %) |
| &nbsp;&nbsp;dont réelles bien classées | 100 % | 100 % |

Les métriques de génération sont calculées sur 200 formes générées contre 200 réelles (40 par famille). Un 1-NNA global proche de 50 % ne veut **pas** dire que les formes générées sont indiscernables : il se décompose en deux moitiés très inégales. Une vraie forme a toujours pour plus proche voisin une autre vraie forme (100 %), car les formes générées, plus diffuses, restent plus loin d'elle que ses voisines réelles. À l'inverse, une forme générée a presque toujours pour plus proche voisin une vraie forme (7 %) : elle se rapproche des vraies plus que des autres formes générées. Le score global n'est donc qu'une moyenne de ces deux erreurs opposées ; c'est la séparation des deux moitiés qui mesure l'écart restant, et `evaluate_generation.py` l'affiche. L'EMA devient aussi nettement utile : sans elle, l'écart médian remonte à 0.006–0.008. Tirer 30 % des instants d'entraînement dans $[0.9, 1]$ (`late_t_prob`), là où se résout le détail de surface, aide à 30 époques (MMD 0.00131 contre 0.00159) mais n'apporte presque plus rien à 90 (MMD 0.00093, un run) ; l'option reste désactivée.

### Nombre de pas d'intégration (couplage indépendant)

Sur le modèle à 90 époques (seed 0), avant le couplage OT, en faisant varier `sampling.num_steps` et `sampling.solver` :

| Solveur, pas | MMD-CD | COV-CD | Écart médian à la surface |
|---|---|---|---|
| Heun 2 | 0.00297 | 23 % | 0.0147 |
| Heun 3 | 0.00176 | 40 % | 0.0108 |
| Heun 5 | 0.00125 | 46 % | 0.0073 |
| **Heun 10** | 0.00108 | 57 % | 0.0059 |
| **Heun 20** | 0.00101 | 56 % | 0.0053 |
| Heun 40 | 0.00098 | 56 % | 0.0047 |
| Euler 10 | 0.00161 | 18 % | 0.0097 |
| Euler 20 | 0.00110 | 35 % | 0.0067 |
| Euler 40 | 0.00100 | 46 % | 0.0049 |

Chaque pas de Heun coûte deux évaluations du réseau. Heun 10 (20 évaluations) garde presque toute la qualité pour deux fois moins de calcul que le défaut, et fait mieux qu'Euler 20 à coût égal, surtout en couverture. En dessous de 5 pas, la qualité s'effondre. Le couplage OT ci-dessous change ce tableau.

### Couplage OT par forme

Après 90 époques, la surface plafonnait autour de 0.005 d'écart médian, et aucun des leviers suivants ne la faisait vraiment descendre (un run chacun, 200 contre 200, référence 0.0050 à 0.0053) :

| Essai | Écart médian à la surface | MMD-CD |
|---|---|---|
| Taux d'apprentissage en cosinus avec échauffement (`lr_schedule`) | 0.0052 | 0.00102 |
| Modèle élargi (largeur 384, 23 M de paramètres) | 0.0049 | 0.00094 |
| Temps multiplié par 1000 avant l'encodage sinusoïdal (`time_scale`, 2 runs) | 0.0050 | 0.00095 à 0.00096 |
| Attention locale sur les 8 plus proches voisins dans chaque bloc (`local_k`) | 0.0054 | 0.00106 |

Le plateau n'est pas non plus un défaut de généralisation (même écart, 0.0053, sur des squelettes d'entraînement et sur des squelettes nouveaux) ni une ambiguïté d'échelle (l'écart reste entre 0.005 et 0.008 pour des rayons d'os de 0.04 à 0.32, alors qu'une erreur d'échelle le rendrait proportionnel au rayon). Un flou de largeur constante, qui résiste à la capacité, à la durée et à l'optimiseur, désigne plutôt la cible d'apprentissage : avec un couplage indépendant, le signal du détail de surface est noyé dans la variance de $x_1 - x_0$.

| 90 époques, bf16 | Couplage indépendant | OT + 20 % de bruit indépendant | **OT pur** (2 runs) |
|---|---|---|---|
| Loss finale | 1.25 | 0.29 | **0.013** |
| Écart médian à la surface | 0.0052 | 0.0094 | **0.0040 / 0.0042** |
| Biais vers l'extérieur (écart signé moyen) | +0.0019 | +0.0033 | **+0.0003 / +0.0002** |
| MMD-CD | 0.00097 | 0.00162 | **0.00092 / 0.00095** |
| COV-CD | 55 % | 50 % | 57 % / 52 % |
| Famille reconnue | 100 % | 100 % | **100 % / 100 %** |
| CD vers sa famille | 0.0010 | 0.0018 | **0.0010 / 0.0010** |

L'appariement pur réduit l'écart à la surface d'environ 20 % et fait presque disparaître le biais vers l'extérieur. Mélanger du bruit indépendant, même 20 %, ramène la variance et fait pire que la référence. Avec le générateur v2, le couplage OT faisait chuter la reconnaissance de famille à 42 % ; avec le générateur v4, il n'y a plus de perte.

Les trajectoires deviennent presque droites, ce qui rend l'échantillonnage bien moins coûteux (run 0) :

| Solveur, pas | Évaluations du réseau | Écart médian à la surface | MMD-CD | COV-CD |
|---|---|---|---|---|
| Heun 2 | 4 | 0.0071 | 0.00124 | 57 % |
| Heun 3 | 6 | 0.0058 | 0.00107 | 56 % |
| Heun 5 | 10 | 0.0048 | 0.00098 | 57 % |
| Euler 5 | 5 | 0.0039 | 0.00093 | 57 % |
| **Euler 10** (défaut) | 10 | **0.0038** | **0.00092** | 58 % |
| Heun 10 | 20 | 0.0042 | 0.00094 | 57 % |
| Heun 20 | 40 | 0.0040 | 0.00092 | 57 % |

Euler 5 fait aussi bien que Heun 20 avec huit fois moins d'évaluations ; en Euler, le 1-NNA côté générées remonte un peu (7 à 11 %, contre 0 à 3 % en Heun).

### Perturbation du bruit apparié (Not-So-OT)

Not-So-OT (ICLR 2025) trouve, sur ShapeNet, que l'OT pur fait moins bien qu'un OT légèrement perturbé, $x_0' = \sqrt{1-\beta}\,x_0 + \sqrt{\beta}\,\varepsilon$ (`data.ot_noise_beta`). Ce n'est pas le même mélange que les « 20 % de bruit indépendant » plus haut, qui remplaçaient des tirages entiers. Sur nos créatures (200 contre 200, Euler 10, un run par β sauf mention) :

| | β = 0 (2 runs) | β = 0.05 | β = 0.2 |
|---|---|---|---|
| Écart médian à la surface, 90 époques | 0.0038 / 0.0040 | 0.0036 | 0.0038 |
| MMD-CD, 90 époques | 0.00092 / 0.00094 | 0.00089 | 0.00089 |
| COV-CD, 90 époques | 58 % / 56 % | 54 % | 51 % |
| Écart médian à la surface, 180 époques | 0.0029 / 0.0030 | 0.0029 | |
| MMD-CD, 180 époques | 0.00084 / 0.00085 | 0.00083 | |

L'avance de β = 0.05 à 90 époques est de l'ordre de l'écart entre deux runs de β = 0, et elle disparaît à 180 époques. La perturbation n'apporte rien de mesurable ici, et la couverture baisse quand β augmente : β reste à 0. La différence avec Not-So-OT tient sans doute aux données (des formes simples autour d'un squelette, conditionnées, contre ShapeNet sans condition) et à la métrique.

### Durée d'entraînement avec le couplage OT

Avec la cible devenue presque déterministe, la loss continue de baisser bien après 90 époques (0.0129 à 90, 0.0103 à 360), et la surface s'affine avec elle (200 contre 200, Euler 10) :

| | 90 époques | **180 époques** (2 runs) | 180 époques, cosinus | 360 époques |
|---|---|---|---|---|
| Écart médian à la surface | 0.0038 | **0.0029 / 0.0030** | 0.0030 | 0.0026 |
| p90 | 0.0116 | **0.0088 / 0.0091** | 0.0093 | 0.0076 |
| MMD-CD | 0.00092 | **0.00084 / 0.00085** | 0.00086 | 0.00082 |
| COV-CD | 58 % | 57 % / 56 % | 54 % | 56 % |
| 1-NNA côté générées | 7 % | 2 % / 2 % | 6 % | 1 % |
| Famille reconnue (CD) | 100 % (0.0010) | **100 % (0.0009) / 100 % (0.0009)** | | |

Le gain vient de la durée, pas du calendrier : un taux constant fait aussi bien qu'une décroissance en cosinus. Le run de 360 époques passe par 0.0031 à 180 époques et 0.0028 à 270 : le gain continue mais ralentit, et 180 époques est le défaut (environ 32 min). Réduire les tirages de bruit OT de 8 à 2 par forme ne change rien à 90 époques (écart médian 0.0041 contre 0.0040, MMD 0.00094 contre 0.00092) : la diversité du bruit apparié ne limite pas le modèle.

### OT sur GPU pendant l'entraînement

L'appariement exact (hongrois sur CPU) prend des secondes par forme et ne peut pas être précalculé pour des dizaines de milliers de créatures déformées. `models/ot_gpu.py` le remplace par un Sinkhorn entropique sur GPU (ε recuit de 0.3 à 0.01, 20 itérations), arrondi en permutation exacte, sur 4 blocs aléatoires de 512 points : 0.29 s par lot de 32 à 2048 points, pour un coût de transport 1,09 fois l'optimum (`data.online_ot`). Sur les quadrupèdes (200 contre 200, Euler 10) :

| | OT exact | OT GPU |
|---|---|---|
| Écart médian à la surface, 90 époques | 0.0038 / 0.0040 | 0.0036 |
| Écart médian à la surface, 180 époques | 0.0029 / 0.0030 | 0.0028 |
| MMD-CD, 180 époques | 0.00084 / 0.00085 | 0.00082 |
| COV-CD, 180 époques | 57 % / 56 % | 54 % |

L'approximation ne coûte rien de mesurable : c'est le couplage du modèle à squelette libre.

Le modèle publié et la visionneuse utilisent le générateur v4, `data_scale: 4`, le couplage OT pur, 180 époques en bf16 à taux constant (run 0) et Euler 10.

## 🧬 Données Articulation-XL (en cours)

Étape suivante : passer des quadrupèdes procéduraux à des créatures de toutes espèces (conception : [conception.md](conception.md)). `scripts/build_axl_cache.py` lit [Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0) (CC-BY-4.0, via [son miroir Parquet](https://huggingface.co/datasets/chibifire/datasource-articulation-xl2-parquet)) groupe de lignes par groupe de lignes, sans télécharger les 25 Go de maillages. Il garde les créatures (animaux, créatures mythiques, personnages, jouets), échantillonne 8192 points avec leurs poids de peau, oriente chaque modèle (haut +Y, avant +X) et le ramène au rayon 1. `data/axl/dataset.py` déforme ensuite chaque créature par son squelette : longueur des os, épaisseur, pose, parties qui rétrécissent ou disparaissent. Il tire aussi 70 % d'animaux.

| | Entraînement | Test |
|---|---|---|
| Créatures retenues | 40 218 (10 948 animaux) | 1 736 (494 animaux) |
| Taille du cache | 4,8 Go | 0,2 Go |
| Orientation, échecs nets à l'œil (200 créatures) | 6 % (12,5 % au pire) | |

Rapport complet et planches : [`axl/report.md`](axl/report.md). Les données dérivées ne sont pas republiées.

### Premier modèle à squelette libre (axl_v3)

10,8 M de paramètres, 10 époques sur 40 209 créatures en bf16, environ 4 h 15 sur une RTX 4060 Laptop. Évaluation sur 200 créatures de test (squelettes jamais vus), Euler 10 :

| | Squelette seul | Squelette + z |
|---|---|---|
| MMD-CD | 0.0125 | 0.0123 |
| COV-CD | 72 % | 73 % |
| 1-NNA (50 % idéal) | 26,5 % | 26,2 % |
| Écart médian au nuage réel | 0.051 | 0.051 |

Sensibilité au squelette (z fixé) : 0.68. Planche : [`axl/plate_axl_v3.png`](axl/plate_axl_v3.png).

Les silhouettes suivent le squelette (posture, proportions, humanoïdes nets), mais la surface est floue, les parties fines (pattes, queues, oreilles) se perdent dans le volume, et les têtes ne sont pas lisibles. Le code de forme z ne sert presque pas : avec le z d'une créature réelle, la génération n'est pas plus proche d'elle (0.0510 contre 0.0512), c'est un effondrement du postérieur (|μ| ≈ 0.07).

Deux premiers essais se sont effondrés à l'époque 6 (fm de 0.075 à 0.58). La cause : le vecteur de conditionnement de l'AdaLN, non normalisé, s'est emballé (norme du plongement de t de 22 à 197, jeton global du squelette de 1,9 à 52, modulations jusqu'à 78). Un LayerNorm sur ce vecteur l'a supprimé. En chemin : 9 rigs dont une articulation est à plus de 1,5 du centre (jusqu'à 78, alors que le maillage tient dans la sphère unité) sont écartés, car l'augmentation projetait leurs points aussi loin et multipliait la perte du lot par 100 ; les pas non finis sont sautés ; le taux d'apprentissage suit un cosinus avec échauffement.

### Code de forme déterministe (axl_v4)

Même modèle et même entraînement, mais z est la moyenne de l'encodeur, sans bruit ni KL (`stochastic_z: false`). Sur un petit modèle entraîné depuis zéro, ce changement faisait passer le gain apporté par z de 1,6 % à 6,8 % de la perte de flow ; faire aussi entrer z dans chaque point n'apportait rien de plus.

| | Squelette seul | Squelette + z |
|---|---|---|
| MMD-CD | 0.0129 | **0.0090** |
| COV-CD | 74 % | **91 %** |
| 1-NNA (50 % idéal) | 26,8 % | **11,7 %** |
| Écart médian au nuage réel | 0.051 | **0.045** |

Planche : [`axl/plate_axl_v4.png`](axl/plate_axl_v4.png).

z porte maintenant de l'information : avec le code d'une créature réelle, la génération s'en rapproche nettement. Un 1-NNA sous 50 % signifie que les générations sont plus proches de leur cible que d'un tirage indépendant, ce qui est attendu d'une quasi-reconstruction. Sans z, le modèle reste au niveau de la v3.

Revers : la sensibilité au squelette, z fixé, tombe de 0.68 à 0.19. Une partie de la forme passe désormais par z plutôt que par le squelette. Pour les chimères, où l'on mélangera à la fois les squelettes et les codes, c'est à surveiller : un z trop dominant ferait suivre le code plutôt que le squelette mélangé. Visuellement, la surface reste floue et les têtes restent illisibles ; ce sera le rôle de la passe visage.

### Passe visage : premier essai (head_trial)

Un second modèle (6 M de paramètres) apprend les têtes recadrées dans un rayon de 0.25 autour de l'articulation de tête nommée, ramenées à l'échelle unité. Il est conditionné par le squelette voisin et par le code z de la créature (encodeur de `axl_v4`, figé). 32 940 créatures ont une tête utilisable. Entraînement de 3 époques, 48 min. Évaluation sur 200 créatures de test, en écart médian des points générés aux vrais points dans la tête (unités de la créature) :

| | Écart dans la tête |
|---|---|
| `axl_v4` (corps entier) | 0.030 |
| Passe visage, avec z | 0.032 |
| Passe visage, squelette seul | 0.036 |
| Repère : la vraie tête d'une autre créature | 0.035 |
| Repère : une boule uniforme | 0.047 |

Planche : [`axl/plate_head_trial.png`](axl/plate_head_trial.png). Toutes les têtes générées se ressemblent : une boule parcourue de filaments. Le seuil fixé (0.018) n'est pas atteint. Sensibilité au squelette local, z fixé : 0.12 ; 0,38 s par tête sur la RTX 4060.

### Passe visage : second essai sur têtes denses (head_trial2)

Le cache principal n'a qu'environ 200 à 300 points sur une tête humanoïde. Un cache dense des têtes a donc été construit : 8192 points de surface tirés des maillages dans le rayon de la tête, avec leurs poids de peau, pour 33 663 créatures (3,7 Go, environ 20 min). Les vraies têtes y sont détaillées : visages, lunettes, cheveux. Le même modèle, réentraîné 3 époques (50 min) sur ces têtes, et évalué face aux têtes denses :

| | Écart dans la tête |
|---|---|
| `axl_v4` (corps entier) | 0.028 |
| Passe visage, avec z | 0.028 |
| Passe visage, squelette seul | 0.030 |
| Repère : la vraie tête d'une autre créature | 0.040 |
| Repère : une boule uniforme | 0.047 |

Planche : [`axl/plate_head_trial2.png`](axl/plate_head_trial2.png). Toutes les lignes partent du même bruit, et les têtes générées y sont presque identiques d'une créature à l'autre : le modèle a appris une tête moyenne et se sert à peine de son conditionnement (sensibilité au squelette local 0.12). Des données plus denses ne suffisent donc pas ; c'est le conditionnement du modèle de tête qui est en cause.

### Génération dans le navigateur

Le réseau de vitesse de `axl_v4` exporté en ONNX (43,7 Mo) tourne dans ONNX Runtime Web 1.20.1 sur WebGPU. La boucle d'Euler (10 pas) est en JavaScript. Sur 2048 points, l'écart maximal avec PyTorch est de 2·10⁻⁵. Chrome sous Windows ignore le choix du GPU (`powerPreference`) et a pris le GPU intégré AMD (RDNA 2), pas la RTX 4060 :

| Points | Secondes par créature |
|---|---|
| 2048 | 9,4 |
| 4096 | 30,9 |
| 8192 | 44,3 |

Le budget de 1 à 2 s n'est atteint à aucune taille sur ce GPU intégré. Banc : [`bench/webgpu/`](../bench/webgpu/), modèle à régénérer avec `scripts/export_onnx.py`.

---

## ⚠️ Limites

- **Données procédurales, pas SMAL** : les formes sont des cylindres échantillonnés autour d'un squelette paramétrique inspiré de la topologie SMAL, pas le modèle SMAL lui-même (`shape_betas` est inutilisé). La variabilité intra-famille est faible (±3 % sur les proportions).
- **100 % de reconnaissance, sur un test facile** : avec le générateur v4, les 5 familles sont séparées par construction (proportions, écartement, port de tête) et leur variabilité interne est faible ; ce score mesure que le modèle suit le squelette, pas qu'il généralise à de vrais animaux.
- **Précision** : les formes générées restent environ 1,3 fois plus éloignées de leur famille que deux créatures réelles entre elles (0.0009 contre 0.0007), et leur surface reste plus diffuse que celle des vraies formes (écart médian 0.0029 contre 0.0004). Un classifieur au plus proche voisin reconnaît encore toutes les vraies formes (1-NNA côté réelles : 100 %).
- **L'autoguidage n'aide pas ici** (`--guide-checkpoint`, avec un petit modèle de 8 époques comme guide) : à $w = 1.5$, il porte une seed à 100 % de reconnaissance (modèles du générateur v3), mais divise presque la couverture par deux (COV 62 % → 32 %) ; au-delà, les formes se dégradent. Restreindre le guidage à un intervalle de $t$ (`--guidance-interval`) ne fait que l'atténuer.
- **Greffe** : la jonction aligne le sous-arbre donneur par translation, sans mise à l'échelle ni rotation.
- **Une seule seed par variante intermédiaire** dans l'ablation. Le modèle final varie de 90 à 95 % selon la seed (3 runs), et l'évaluation sur 40 squelettes a elle-même une incertitude d'environ ±8 points.
- **Coût du couplage OT** : l'appariement exact coûte environ 2 s par tirage et par forme ; il est précalculé une fois pour 8 tirages par forme (environ 30 min sur 12 cœurs pour 500 formes). Doubler le jeu de données doublerait ce coût ; 2 tirages par forme donnent toutefois le même résultat que 8.


## Passe visage : troisième essai, code propre aux têtes (head_trial3)

**Diagnostic préalable.** On a fait apprendre par cœur au modèle 100 têtes d'entraînement (3 000 pas, sans augmentation). L'écart entre une tête générée et sa vraie tête tombe à 0.0117, contre 0.0282 avec la tête d'une autre créature. Le modèle sait donc reproduire des têtes individuelles. L'échec de l'essai 2 venait du conditionnement : le code z du corps décrit trop mal le visage.

**Essai 3.**
- Le modèle de tête apprend son propre code $z_{tête}$ à partir des recadrages (`head_code: true`).
- Entraînement : 3 époques sur 33 662 têtes denses, 50 min. La perte passe de 0.155 à 0.080 (0.087 pour l'essai 2).
- Évaluation : 200 créatures de test, avec $z_{tête}$ encodé depuis la vraie tête dense.

| Écart médian dans la tête | Essai 2 (z du corps) | Essai 3 (z de tête) |
|---|---|---|
| `axl_v4` | 0.0279 | 0.0279 |
| passe visage avec z | 0.0276 | **0.0235** |
| passe visage, squelette seul | 0.0302 | 0.0308 |
| sensibilité au squelette local | 0.12 | 0.06 |
| temps par tête (2048 points) | 362 ms | 373 ms |

Seuil : 0.018. **NO-GO.**

**Planche** (`docs/axl/plate_head_trial3.png`) :
- les têtes générées se différencient davantage : têtes larges et plates pour les chapeaux et les têtes d'oiseau, têtes rondes pour les humanoïdes ;
- la surface reste diffuse, avec des points éparpillés autour d'une forme moyenne ;
- les détails (visage, lunettes, cornes) manquent.

Le z de tête domine maintenant presque entièrement le squelette local (sensibilité 0.06).

**Pas d'Euler (même checkpoint, tête seule ; le corps garde 10 pas).**

| Pas | avec z | squelette seul | temps par tête |
|---|---|---|---|
| 10 | 0.0235 | 0.0308 | 373 ms |
| 30 | 0.0233 | 0.0315 | 1076 ms |
| 50 | 0.0232 | 0.0316 | 1825 ms |

Passer de 10 à 50 pas ne gagne que 0.0003. La planche à 50 pas est identique à celle à 10 pas. Le flou autour de la surface est donc appris par le modèle et ne vient pas de l'intégration. On reste à 10 pas.

## Nettoyeur de surface : essai court (cleaner_trial), arrêt tôt

But : un réseau séparé, entraîné seulement sur de vraies surfaces, qui ramène sur la surface les points du flou de `axl_v4` (spec `docs/superpowers/specs/2026-10-27-nettoyeur-surface-design.md`). Règle d'arrêt tôt : passer sous 25 % de points à plus de 0.05 après un essai local d'une heure au plus.

**Nettoyeur** : chaque point lit ses 64 plus proches voisins (PointNet local à deux niveaux, aucune mise en commun sur le nuage entier), 70 000 paramètres. Entraînement sur des surfaces réelles sous-échantillonnées (2048 à 8192 points) et perturbées par un bruit gaussien d'intensité tirée par créature, calibré sur `axl_v4` : à l'intensité 0.05, il donne 0.035 de médiane, 0.099 de p90 et 34.5 % au-delà de 0.05, contre 0.035, 0.092 et 34.7 % pour le générateur. Essai : 15 époques de 20 000 surfaces, 55 min sur la RTX 4060.

Mesures sur les 60 créatures d'évaluation (8192 points, z encodé) :

| | points à plus de 0.05 | écart médian | couverture (médiane / p90) |
|---|---|---|---|
| générateur parfait | 0 % | 0.013 | 0.013 / 0.023 |
| `axl_v4` brut (référence retrouvée) | 34.7 % | 0.035 | 0.022 / 0.051 |
| nettoyé, 1 passe | 31.9 % | 0.033 | 0.025 / 0.065 |
| nettoyé, 3 passes | 30.0 % | 0.032 | 0.033 / 0.079 |
| *bruit artificiel σ 0.05, brut* | *35.0 %* | *0.035* | *0.018 / 0.028* |
| *bruit artificiel σ 0.05, nettoyé, 3 passes* | *3.3 %* | *0.018* | *0.017 / 0.033* |

**Lecture** :
- Le nettoyeur **fonctionne** sur le bruit qu'il a appris : de 35 % à 3 %, sans perte de couverture.
- Sur `axl_v4`, il **ne gagne que 3 à 5 points** et dégrade la couverture : l'arrêt tôt est déclenché.
- Les points éloignés du générateur ne bougent presque pas (déplacement médian 0.0075 pour des points à 0.064 de la surface). Localement, le flou de `axl_v4` ne ressemble pas à du bruit : c'est une couche dense et cohérente, que le réseau prend pour de la surface.
- La planche (`docs/axl/plate_cleaner_trial.png`) le confirme : les contours se resserrent un peu, mais une partie du flou est une **erreur de forme** (tête cubique du robot, ailes et antennes de l'insecte absentes), qu'aucun nettoyage local ne peut corriger.

**Conséquence** : le flou doit se corriger dans le générateur, ce qui est le plan B de la spec (voisinage local dans le réseau, entraînement qui insiste sur la fin de la trajectoire). Le nettoyeur reste disponible en finition (`checkpoints/cleaner_trial`, export ONNX testé).

![Nettoyeur, essai court](axl/plate_cleaner_trial.png)

## Modèle à jetons de forme : essai court (parts_trial)

But (spec `docs/superpowers/specs/2026-10-27-modele-corps-parties-design.md`) : garder les parties sans os (ailes, antennes, coins d'une tête cubique), que le code de 64 nombres efface.
- **Changement** : le code z unique, calculé sur 512 points, est remplacé par 32 jetons de 128 nombres, lus sur 2048 points par un encodeur à requêtes apprises. Le générateur les consulte à chaque couche par une attention croisée, et la perte pèse jusqu'à deux fois plus les points loin du squelette.
- **Taille** : 14.4 M de paramètres, contre 10.8 M.
- **Comparaison à budget égal** : une base `axl_v4` réentraînée pendant la même durée (base_2h : 8 × 20 000 créatures, 106 min ; jetons : 7 × 20 000, 108 min).

« Perdu » = aucun point généré à moins de 0.03 du point réel ; « loin » = à plus de 0.25 du squelette. Les taux portent sur tous les points réels mis ensemble, comme l'état des lieux.

| | perdus loin (éval / val) | perdus en tout (éval / val) | générés à plus de 0.05 (éval) | sensibilité au squelette |
|---|---|---|---|---|
| `axl_v4` (10 époques, 4 h 15) | 52.1 % / 47.9 % | 30.6 % / 25.5 % | 34.7 % | 0.19 |
| base_2h | 57.2 % / 51.8 % | 33.7 % / 28.2 % | 40.8 % | 0.21 |
| jetons, parts_trial | **47.1 % / 44.1 %** | 30.6 % / 25.5 % | 35.3 % | **0.07** |

**Lecture** :
- La règle d'arrêt tôt (au moins 10 points de mieux que la base sur l'évaluation) passe **de justesse** : 10.1 points. Sur la validation, le gain n'est que de 7.7 points.
- Les jetons rapprochent un modèle de 2 h de `axl_v4` complet (4 h 15) ; ils ne le dépassent pas nettement.
- **Le squelette est presque ignoré** : la sensibilité tombe à 0.07, sous le garde-fou de 0.19. Les jetons décrivent tout, y compris ce que le squelette devrait fixer.
- **Planches** : la planche des parents (`docs/axl/plate_parts_trial_parents.png`) est presque identique à celle de la base (`docs/axl/plate_base2h_parents.png`). L'insecte garde ses ailes dans les deux, mais toujours pas ses antennes, et la tête du robot reste ronde. La planche de mélange (`docs/axl/plate_parts_trial_mix.png`) montre des fondus continus, sans débris ni morceaux flottants, mais flous et peu typés.

![Jetons, parents](axl/plate_parts_trial_parents.png)
![Jetons, mélange](axl/plate_parts_trial_mix.png)

## Os pour les appendices : essai court (appendage_trial)

But (spec `docs/superpowers/specs/2026-10-28-os-appendices-design.md`) : donner des os aux parties qui n'en ont pas, puisque le modèle habille bien les os.
- **Extraction** : les points à plus de 0.25 du rig forment des régions connexes. Chacune reçoit une branche qui suit son axe (centroïdes de niveaux de distance géodésique, scission aux embranchements, au plus 48 os par créature).
- **Annexe** : les os sont stockés à côté du cache (400 Mo pour l'entraînement, 14 min sur 8 cœurs ; 9 os ajoutés en médiane, aucun pour 34 % des créatures).
- **Effet sur le squelette** : la part des points à plus de 0.25 du squelette passe de 22.6 % à 1.8 % (évaluation) et de 18.1 % à 2.3 % (validation) ; voir `docs/axl/plate_appendage_rigs.png`.
- **Entraînement** : architecture `axl_v4` inchangée (code de 64 nombres), points d'appendice tirés 4 fois plus souvent, recalcul au-delà de 80 articulations (les rigs étendus montent à 147). 6 époques de 20 000 créatures en 100 min, arrêtées par le budget avant la 7e.

Les points perdus sont mesurés par rapport au **squelette d'origine**, contre le même nuage réel uniforme que les autres modèles. Le code z est calculé sur un nuage tiré avec le même sur-tirage.

| | perdus loin (éval / val) | perdus en tout (éval / val) | générés à plus de 0.05 (éval) | sensibilité au squelette |
|---|---|---|---|---|
| `axl_v4` (4 h 15) | 52.1 % / 47.9 % | 30.6 % / 25.5 % | 34.7 % | 0.19 |
| base_2h | 57.2 % / 51.8 % | 33.7 % / 28.2 % | 40.8 % | 0.21 |
| jetons (2 h) | 47.1 % / 44.1 % | 30.6 % / 25.5 % | 35.3 % | 0.07 |
| **os d'appendice (2 h)** | **35.5 % / 34.4 %** | 34.3 % / 29.8 % | **33.2 %** | **0.57** (rigs étendus) |

**Lecture** :
- **Le critère passe nettement** : 21.7 points de mieux que la base sur l'évaluation, 17.4 sur la validation (10 exigés sur les deux). Le flou baisse aussi (33.2 %, mieux que `axl_v4` complet).
- **Le squelette redevient décisif** : sensibilité 0.57. En génération sans code (squelette seul), la couverture passe de 69.5 % à 90.5 % et le 1-NNA de 33 % à 11.5 %.
- **Le prix** : les points perdus au total montent un peu (34.3 % contre 33.7 %). Le sur-tirage déplace des points vers les appendices, et les corps paraissent plus clairsemés.
- **Planche des parents** (`docs/axl/plate_appendage_trial_parents.png`) :
  - la longue queue fine de 054774fa apparaît ;
  - les ailes de l'insecte et de la chauve-souris sont nettes ;
  - la tête du robot devient une masse dense au sommet, encore arrondie ;
  - les deux antennes de l'insecte se fondent en une seule pointe.
- **Planche de mélange** (`docs/axl/plate_appendage_trial_mix.png`) : pas de débris ni de superposition. Mais le squelette du parent dominant fixe maintenant l'essentiel de la forme : le mélange des codes compte peu, et la créature bascule d'un parent à l'autre à 50 %. Fondre deux squelettes relève de l'étape des chimères.

![Os d'appendice, parents](axl/plate_appendage_trial_parents.png)
![Os d'appendice, mélange](axl/plate_appendage_trial_mix.png)

## Os d'appendice : entraînement complet sur Kaggle (appendage_v1)

Même configuration que l'essai court (`configs/appendage_config.yaml`), entraînée sur une T4 Kaggle en fp16 (la carte n'a pas de bf16) : 58 époques de 20 000 créatures, en deux sessions de 690 min (40 époques, puis reprise pour les 18 dernières), 17 à 20 créatures/s, perte finale 0.0749. 29 pas fp16 non finis sautés sur 72 500. Quota Kaggle consommé : environ 17,7 h sur 30. Outillage : `scripts/kaggle_job.py` et `scripts/kaggle_kernel.py`.

Le checkpoint retenu est celui de l'**époque 58** : sur la validation, il est le meilleur en perdus loin (28.9 %, contre 29.0 % à l'époque 40, 29.1 % à la 50) et en flou (15.7 %). Le plateau commence dès l'époque 40.

| | perdus loin (éval / val) | perdus en tout (éval / val) | générés à plus de 0.05 (éval / val) | sensibilité au squelette |
|---|---|---|---|---|
| but | < 30 % | < 18 % | ≤ 34.7 % | ≥ 0.19 |
| `axl_v4` (4 h 15) | 52.1 % / 47.9 % | 30.6 % / 25.5 % | 34.7 % / 24.5 % | 0.19 |
| os d'appendice (2 h) | 35.5 % / 34.4 % | 34.3 % / 29.8 % | 33.2 % / 26.3 % | 0.57 |
| **appendage_v1 (Kaggle, ép. 58)** | **26.1 % / 28.9 %** ✅ | 29.0 % / 24.6 % ❌ | **22.3 % / 15.7 %** ✅ | **0.49** ✅ |

En génération sur 200 créatures de test (rigs étendus) :
- squelette seul : COV-CD 95 %, écart médian au nuage réel 0.040 ;
- squelette et code : COV-CD 98 %, écart médian au nuage réel 0.038.

**Lecture** :
- **Trois buts sur quatre sont atteints.** Les parties loin du squelette sont moitié moins perdues qu'avec `axl_v4` (26.1 % contre 52.1 %), et le flou recule de 12 points.
- **Le but des points perdus en tout n'est pas atteint** (29.0 % pour moins de 18 %). Il fait à peine mieux que `axl_v4` : les corps restent clairsemés par endroits, et le sur-tirage des appendices y prend sa part.
- **Planche des parents** (`docs/axl/plate_appendage_v1_parents.png`) :
  - ailes de l'insecte et de la chauve-souris nettes, trompe et pattes de l'éléphant lisibles ;
  - les deux antennes de l'insecte restent fondues en une seule pointe ;
  - la tête cubique du robot reste arrondie ;
  - un voile de points demeure autour des corps, plus léger qu'avant.
- **Planche de mélange** (`docs/axl/plate_appendage_v1_mix.png`) : aucun débris ni superposition. Le squelette du parent dominant fixe toujours la silhouette : à 10 %, la créature est presque le parent B. Le vrai mélange attend la fusion des squelettes (étape des chimères).
- **Navigateur** : même taille de réseau que `axl_v4` (43,7 Mo en ONNX), écart maximal ONNX/PyTorch de 6·10⁻⁶. Sur le GPU intégré AMD : 9,0 s (2048 points), 28,3 s (4096), 42,5 s (8192) par créature.

![appendage_v1, parents](axl/plate_appendage_v1_parents.png)
![appendage_v1, mélange](axl/plate_appendage_v1_mix.png)

## Os d'appendice à l'inférence : d'où ils viennent, et sans eux

**Décision** : l'utilisateur ne dessine jamais d'os.
- Une créature de la bibliothèque arrive avec son rig étendu, calculé à l'avance depuis son vrai nuage (annexe `<split>_appendages.npz`).
- Dans une chimère, les os d'appendice entrent dans la fusion des squelettes comme les autres os.
- Une retouche future déplace ou étire des os, ou greffe une branche copiée sur une autre créature.
- Pas de modèle qui prédirait les os d'appendice : il ne servirait que pour des squelettes dessinés de zéro.

**Mesure** (`scripts/measure_haze.py generate --skeleton original`) : le modèle `kaggle_s2` (époque 58, rigs étendus) reçoit le seul rig d'origine. Le code z lit le même nuage sur-tiré. 60 créatures par ensemble.

| `kaggle_s2` époque 58 | perdus loin (éval / val) | générés à plus de 0.05 (éval / val) |
|---|---|---|
| rig étendu | 26.1 % / 28.9 % | 22.3 % / 15.7 % |
| rig d'origine seul | 62.0 % / 61.7 % | 36.9 % / 26.9 % |

**Lecture** :
- Sans ses os d'appendice, le modèle fait pire que les modèles entraînés sans eux (`axl_v4` : 52.1 %, base_2h : 57.2 %). Il compte sur ces os pour placer les parties fines.
- La fusion des chimères ne doit donc jamais perdre un os d'appendice en route.
- Remède possible si la fusion s'avère fragile : retirer au hasard des os d'appendice à l'entraînement, comme `z_drop_prob` pour le code.

## Champs par os : premier test (essais 1 à 4)

**Idée** : chaque articulation lit, dans son repère local, les points de surface qu'elle possède. Un décodeur partagé en tire un champ d'occupation. Un point de l'espace prend le maximum doux des champs de ses articulations les plus proches. Aucun code ne décrit la créature entière : le squelette porte la forme, et deux parties sur deux os restent deux champs. La surface est extraite par marching cubes. Le plafond est l'occupation exacte du vrai maillage, extraite sur la même grille.

**Essais** (budget de 4, entraînement sur les 2003 créatures, 40 époques, notation sur les 60 créatures de validation) :

| essai | changement | durée | `out>0.02` | `out>0.05` | perdus en tout | perdus loin |
|---|---|---|---|---|---|---|
| 1 | hidden 128, code 64 (0,10 M param.) | 13 min | 0.870 | 0.465 | 0.652 | 0.851 |
| 2 | hidden 384, code 128 (0,86 M) | 70 min | 0.787 | 0.278 | 0.538 | 0.816 |
| 3 | 8 codes par os lus par attention (0,65 M) | 85 min | 0.825 | 0.367 | 0.553 | 0.819 |
| **4** | **essai 2 + perte équilibrée** | 71 min | **0.448** | **0.121** | **0.274** | 0.545 |
| `appendage_v1` | | | 0.595 | 0.157 | 0.246 | 0.289 |
| plafond | | | 0.070 | 0 | 0.064 | 0.119 |

**Diagnostics** :
- Essais 1 et 2 : surfaces réelles sans voile, mais gonflées. Décaler le seuil ne fait qu'échanger faux dedans et faux dehors. Le modèle de l'essai 2 apprend une seule créature à 99,5 % : le décodeur et l'union peuvent être nets.
- Essai 3 : plusieurs codes par os ne changent rien. Le goulot n'était pas le code.
- Cause du gonflement : l'épaississement (0.008) dépasse l'écart des requêtes proches (0.005). Presque toutes sont étiquetées dedans, et le modèle voit rarement le côté extérieur de la frontière (76 à 86 % d'erreur sur les requêtes dehors à moins de 0.02).
- Essai 4 : donner le même poids total au dedans et au dehors divise par deux les points générés hors de la surface. Les parties fines s'amincissent et se fragmentent en partie (perdus loin 0.545).

**Évaluation unique de l'essai 4** (60 créatures d'évaluation, avec l'insecte et le robot) :

| | `out>0.02` | `out>0.05` | perdus en tout | perdus loin |
|---|---|---|---|---|
| essai 4 | 0.634 ❌ | 0.258 | 0.369 ❌ | 0.558 ❌ |
| `appendage_v1` | 0.653 | 0.223 | 0.290 | 0.261 |
| plafond | 0.107 | 0 | 0.084 | 0.095 |
| but | < 0.25 | | < 0.18 | ≤ 0.2606 |

Coins de la tête du robot (distance au plus proche point généré, but < 0.04) :

| | 8 coins |
|---|---|
| réel | 0.024 0.025 0.035 0.035 0.038 0.033 0.044 0.043 |
| plafond | 0.024 0.016 0.025 0.029 0.021 0.031 0.034 0.032 |
| essai 4 | 0.028 0.032 0.033 0.028 0.040 0.067 0.043 0.077 |
| `appendage_v1` | 0.025 0.094 0.100 0.101 0.090 0.079 0.061 0.086 |

**Lecture** :
- **Aucun but chiffré n'est atteint.** L'essai 4 génère un peu moins hors de la surface qu'`appendage_v1`, mais perd deux fois plus de parties loin du corps.
- **Le plafond passe tous les buts** : la représentation par os n'est pas le frein, c'est l'apprentissage qui l'est.
- **Planche** (`docs/axl/plate_fields_eval.png`) :
  - les deux antennes de l'insecte sont séparées, là où `appendage_v1` les fond en une pointe ;
  - les tentacules de la pieuvre sont nets et séparés ;
  - la tête du robot reste une boule bosselée entourée de débris : 6 coins sur 8 sous 0.045, mais pas de cube ;
  - les ailes de la chauve-souris éclatent en morceaux flottants, et des débris entourent les grosses têtes : la règle « sans morceaux flottants » n'est pas tenue.
- Calcul : environ 4 h d'entraînement et 12 h de notation sur le GPU local.

![champs par os, évaluation](axl/plate_fields_eval.png)

## Présence d'une partie : la charnière des chimères, mesurée seule

**Question** : le mécanisme de présence de `CreatureDiT` (biais `log(presence)` sur les clés, sous-arbres rétrécis à l'entraînement) fait-il vraiment disparaître une partie quand sa présence tombe à 0 ? Il n'avait jamais été vu seul.

**Protocole** (`scripts/measure_presence.py`, modèle `appendage_v1`) :
- les 60 créatures d'évaluation ; sur chacune, le sous-arbre qui possède le plus de points parmi ceux que l'entraînement peut effacer (au plus un tiers des articulations) ;
- présence 1 ; 0.8 ; 0.6 ; 0.4 ; 0.2 ; 0.1 ; 0, avec le même bruit à chaque niveau et 8192 points ;
- la référence est le vrai nuage rétréci exactement comme à l'entraînement (`data/axl/augment.py`) ;
- trois codes z : celui de la **créature entière** (ce que donnera un parent de chimère), celui lu sur le **nuage rétréci** (comme à l'entraînement), et **aucun** code.

Mesures : points générés à plus de 0.05 de la surface attendue ; part de la partie dans le nuage, rapport généré / attendu ; résidu (points hors de la surface attendue dont le point réel le plus proche, au repos, appartient à la partie) ; saut de Chamfer entre deux niveaux successifs.

| code z | `out>0.05` à 1 → 0.6 → 0.2 → 0 | part générée / attendue à 0.6 / 0.2 | résidu à 1 → 0 | créatures avec plus de 5 % de résidu en plus à 0 |
|---|---|---|---|---|
| créature entière | 23 % → 32 % → 41 % → **44 %** | 1.76 / 2.73 | 13.1 % → 15.2 % | **38 %** (pire : +56 points) |
| nuage rétréci | 23 % → 23 % → 25 % → **26 %** | 1.26 / 1.38 | 13.1 % → **3.2 %** | 0 % |
| aucun | 31 % → 31 % → 32 % → 33 % | 1.39 / 1.70 | 13.6 % → 5.7 % | 3 % |

Aucun saut brusque dans aucun mode : le plus grand saut d'une créature ne dépasse jamais 3 fois son saut médian.

**Lecture** :
- **Le mécanisme de présence fonctionne.** Avec un code cohérent, la partie rétrécit puis disparaît sans laisser de masse, et le voile ne grandit presque pas (23 % → 26 %). Planche : `docs/axl/presence_faded.png`. La tête cubique du robot, la jambe de l'humanoïde et les têtes de 4d4e06ae et de l'éléphant s'effacent proprement.
- **C'est le code de la créature entière qui fait revenir la partie.** Il « réclame » la tête ou la jambe, et le modèle la fait pousser sans os : têtes en boule à présence 0, moignon de jambe (`docs/axl/presence.png`). Les os d'appendice s'effacent encore plus mal (51 % hors surface à 0, contre 30 % pour les os du rig d'origine).
- **La partie rétrécit moins que prévu** même avec un code cohérent (1.26 à 1.38 fois trop de points à 0.6 et 0.2), mais elle reste au bon endroit.

**Conséquence pour les chimères** : un parent ne peut pas donner son code tel quel pour les parties qu'il perd. Pistes :
1. lire le code de chaque parent sur son nuage **privé des parties qui s'effacent dans la fusion** (rétrécies à leur présence), ce qui reproduit le mode « nuage rétréci » mesuré ici ;
2. ou réduire le poids du code des parents (le mode sans code s'efface correctement, au prix de 7 points de voile) ;
3. ou, à l'entraînement, lire parfois le code sur le nuage **non** rétréci, pour apprendre au squelette à primer sur le code.

La piste 1 ne demande aucun entraînement : c'est la première à essayer dans le prototype de fusion.

![présence, code de la créature entière](axl/presence.png)
![présence, code lu sur le nuage rétréci](axl/presence_faded.png)

## Premières chimères : fusion des squelettes

Prototype de l'étape 3, sans aucun entraînement, sur `appendage_v1` (conception : `docs/superpowers/specs/2026-11-02-fusion-squelettes-design.md`).

**Protocole** (`data/axl/chimera.py`, `scripts/chimera_plates.py`) :
- six couples très contrastés du jeu de test, choisis à l'œil sur les planches de candidats (`docs/axl/chimera_candidates_*.png`) : chien–oiseau, éléphant–crocodile, girafe–poisson, rat–abeille, loup–fée ailée, mouton–serpent de mer ;
- les squelettes étendus (os d'appendice compris) sont découpés en chaînes, puis appariés depuis la racine (hongrois avec option « non appariée » et règles dures : sol avec sol, appendice avec appendice, pas de croisement gauche/droite). L'appariement peut descendre de deux niveaux à travers le tronc ; une chaîne de tronc ainsi sautée reste présente (os « virtuel » à la CharacterMixer) ;
- chaînes appariées : union des paramètres d'arc des deux parents et interpolation ; parties propres à un parent : présence = son poids, rétrécies vers leur attache comme à l'entraînement ;
- code de chaque parent lu sur son nuage **après effacement de ses parties propres**, codes mélangés et renormalisés ; même bruit pour tous les poids ; 8192 points ;
- poids de 1 à 0 par pas de 0.1. Part perçue de A : `d_B / (d_A + d_B)`, d étant la distance de Chamfer de l'enfant au parent généré sur son vrai squelette.

| couple | articulations A / B / enfant | part de A à 80/20 · 50/50 · 20/80 | plus grand saut / saut médian | écart dû à la densification A / B (écart entre parents) | fusion | génération |
|---|---|---|---|---|---|---|
| chien–oiseau | 46 / 62 / 104 | 0.81 · 0.36 · 0.24 | 2.2 | 0.019 / 0.040 (0.221) | 9 ms | 1.9 s |
| éléphant–crocodile | 68 / 67 / 130 | 0.74 · 0.48 · 0.24 | 1.5 | 0.024 / 0.036 (0.226) | 10 ms | 1.9 s |
| girafe–poisson | 37 / 38 / 71 | 0.87 · 0.52 · 0.13 | 1.6 | 0.006 / 0.023 (0.369) | 6 ms | 1.9 s |
| rat–abeille | 35 / 95 / 127 | 0.84 · 0.46 · 0.21 | 1.4 | 0.000 / 0.023 (0.361) | 6 ms | 1.9 s |
| loup–fée ailée | 31 / 66 / 94 | 0.91 · 0.52 · 0.10 | 1.9 | 0.024 / 0.013 (0.556) | 6 ms | 1.9 s |
| mouton–serpent de mer | 59 / 65 / 121 | 0.76 · 0.58 · 0.20 | 2.0 | 0.031 / 0.000 (0.335) | 7 ms | 1.9 s |

(Génération sur le GPU local, 8192 points, 10 pas d'Euler. Chiffres refaits le 2026-11-03 avec la règle de taille relative, voir la dernière section.)

**Lecture** :
- **Le curseur est continu** : aucun saut ; le plus grand pas atteint au plus 2.2 fois le pas médian du couple, autour de 50/50, où la taille relative des parties propres change le plus vite. La topologie de l'enfant ne change pas avec le poids, c'était le but.
- **Les pourcentages sont respectés** : la part perçue monte régulièrement avec le poids, et 80/20 reste nettement du côté du parent majoritaire (0.74 à 0.91). L'anti-but « 90/10 donne 50/50 » n'apparaît pas ; à 50/50, l'oiseau domine le chien (part du chien 0.36).
- **La densification du squelette gêne peu** : générer un parent sur le squelette de l'enfant à 100 % plutôt que sur son vrai squelette ne change la forme que de 0 à 0.040, contre 0.22 à 0.56 entre les deux parents.
- **La colonne sans code ressemble beaucoup à l'enfant avec code** : à ce stade, c'est le squelette fusionné qui fait la chimère.
- **Planche** : à 80/20, le chien reste un chien, les parties de l'oiseau ne sont que de petits os rouges ; la girafe se couche progressivement en poisson ; le rat prend les ailes de l'abeille. Les couples quadrupède–bipède (loup–fée) ou à peu de chaînes communes (éléphant–crocodile, mouton–serpent : 51 à 61 articulations non appariées sur 60 à 70) ressemblent davantage à un parent qui s'efface pendant que l'autre pousse qu'à une vraie fusion des traits. C'est le point à juger.
- La fusion prend 6 à 10 ms : elle tiendra dans la visionneuse.
- **Vérifié sur 300 couples tirés au hasard dans le jeu de test** : aucun blocage, et à chaque extrémité l'enfant a exactement les articulations et les os du parent (avec en plus, au plus, des articulations posées sur ses os ou confondues avec elles).

**Limites connues** :
- **Un parent sans branchement** (serpent, ver) ne s'apparie qu'à la chaîne racine de l'autre, souvent réduite au bassin : son corps entier est alors interpolé vers un point, et la colonne de l'autre parent s'efface au lieu de se fondre avec la sienne. Il faudrait autoriser une chaîne unique à s'apparier à un chemin racine → extrémité de l'autre.
- Un seul des deux parents peut atteindre un membre en sautant des segments de tronc ; quand les deux le devraient, le membre reste non apparié.

![chimères](axl/chimera.png)

## Chimères à plusieurs parents, traits tirés au hasard

Suite du prototype à deux parents, toujours sans entraînement, sur `appendage_v1` (conception : `docs/superpowers/specs/2026-11-03-chimeres-n-parents-design.md`).

**Protocole** (`data/axl/chimera_n.py`, `scripts/chimera_n_plates.py`) :
- un squelette commun est construit en fusionnant les parents un à un dans l'ordre de la liste ; chaque articulation garde sa position chez chaque parent et la façon dont il y participe ; la topologie ne dépend donc que de l'ordre des parents, jamais des pourcentages ni du tirage ;
- le squelette est découpé en parties : le corps (chemin de la colonne jusqu'à la tête), la tête (avec mâchoire, oreilles, cornes), et chaque membre entier ; chaque partie reçoit ses propres poids `w'_i ∝ w_i · exp(0.8 ε_i)`, `ε` fixé par la graine, partagé par les parties en miroir ;
- une seule formule relative place chaque articulation par rapport à son parent : elle mélange les parties communes, rétrécit les parties propres à certains parents et accroche chaque partie au corps quel que soit son tirage. Avec deux parents et sans hasard, elle redonne exactement la fusion à deux parents (vérifié par les tests) ;
- code de forme : codes des parents lus sur leur nuage après effacement de leurs parties, mélangés selon les poids globaux et renormalisés ;
- trois mélanges composés à la main (poids égaux) sur 4 tirages plus un sans hasard, et 30 recettes du mode aléatoire (2 à 4 parents du jeu de test, au plus un humanoïde, poids de Dirichlet).

| mélange | articulations parents → enfant | part perçue moyenne (écart entre tirages) | sans hasard | plus grand saut / saut médian | densification | squelette commun | génération |
|---|---|---|---|---|---|---|---|
| chien + oiseau + abeille | 46, 62, 95 → 195 | 0.29 · 0.40 · 0.30 (± 0.04 · 0.06 · 0.02) | 0.25 · 0.44 · 0.30 | 1.5 | 0.023 | 72 ms | 2.1 s |
| girafe + poisson + crocodile | 37, 38, 67 → 136 | 0.34 · 0.36 · 0.30 (± 0.07 · 0.07 · 0.01) | 0.26 · 0.36 · 0.39 | 1.3 | 0.017 | 26 ms | 2.1 s |
| loup + fée ailée + éléphant + rat | 31, 66, 68, 35 → 191 | 0.27 · 0.14 · 0.17 · 0.42 (± 0.04 · 0.03 · 0.02 · 0.03) | 0.27 · 0.19 · 0.31 · 0.23 | 1.4 | 0.034 | 40 ms | 2.1 s |

(Génération sur le GPU local, 8192 points ; « densification » = Chamfer entre le premier parent généré sur le squelette commun à poids 1 et sur son vrai squelette, contre 0.22 à 0.52 entre deux parents ; « squelette commun » = temps de construction, fait une fois par liste de parents.)

**Lecture** :
- **Les pourcentages restent respectés** : sur les 30 recettes aléatoires, la corrélation entre poids globaux et parts perçues est de **0.89** (0.77 avec l'ancienne règle de taille). À poids égaux, les parts restent proches de 1/N, sauf dans le quatuor où le rat domine (0.42) et la fée s'efface (0.14).
- **Le hasard se voit** : d'un tirage à l'autre, la part perçue d'un parent bouge de 0.01 à 0.07 (Chamfer de 0.07 à 0.10 entre deux tirages), et la planche montre des silhouettes nettement différentes pour une même recette (`docs/axl/chimera_n.png`), sans membre coupé entre deux parents ni ailes de tailles différentes.
- **Le curseur reste continu** à graine fixe (plus grand saut ≤ 1.5 fois le saut médian).
- **L'ordre des parents compte, mais moins que le hasard** : sans hasard, chien + oiseau + abeille pris dans l'ordre inverse donne un squelette de 194 articulations au lieu de 195, et un enfant à 0.069 (Chamfer) du premier, contre 0.098 entre deux tirages du même mélange. C'est le prix d'une topologie indépendante des poids.
- **Les squelettes communs grossissent sans gêner la génération** : 136 à 195 articulations pour les mélanges choisis, jusqu'à 282 dans les recettes aléatoires, contre 30 à 100 pour les rigs d'entraînement. La recette la plus grosse se génère en 2.3 s (médiane 2.1 s) avec au plus 322 Mo de mémoire GPU, et générer un parent sur le squelette commun plutôt que sur le sien ne change sa forme que de 0.017 à 0.034.
- **Corrigé depuis (section suivante) : avec l'ancienne règle de taille, à 3 et surtout 4 parents, l'enfant sortait bien plus petit et plus ramassé que ses parents** (planche aléatoire, `docs/axl/chimera_random.png`). Chaque partie propre à un seul parent est rétrécie à son poids (environ 1/N), et peu de parties sont communes à tous les parents. Ce n'est pas l'aspect « hérissé » redouté, mais l'inverse : l'enfant perd de son volume. La règle de taille relative, ci-dessous, le corrige.

![chimères à plusieurs parents](axl/chimera_n.png)
![recettes aléatoires](axl/chimera_random.png)

## Règle de taille relative (2026-11-03)

Avec la première règle, une partie propre à certains parents prenait une taille égale à la somme de leurs poids : à 3 ou 4 parents, chaque partie d'un seul parent tombait vers 1/N et l'enfant rétrécissait. La règle par défaut est désormais **relative** : la taille d'une partie est son poids rapporté au plus grand poids du tirage pour cette partie (au plus 1). Le parent dominant garde ses parties entières, les autres restent proportionnelles à lui. À deux parents : à 80/20, les ailes de l'oiseau font 0.25 au lieu de 0.20 ; à 50/50, elles sont entières ; à 0 %, rien. L'ancienne règle reste disponible (`relative_size=False`).

Comparaison sur les trois mélanges choisis et 12 recettes aléatoires (taille = rayon quadratique moyen de l'enfant rapporté à celui de ses parents, pondéré par leurs poids) :

| règle | taille, 3 parents | taille, 4 parents | taille, recettes aléatoires (médiane) | corrélation poids → part perçue |
|---|---|---|---|---|
| ancienne (taille = poids) | 0.55 | 0.39 | 0.71 | 0.62 |
| racine carrée du poids | 0.67 | 0.60 | 0.78 | 0.68 |
| **relative** | **0.85** | **0.88** | **0.90** | **0.76** |

Sur les 30 recettes aléatoires de la planche, la corrélation passe de 0.77 à 0.89. **Revers** : à 50/50 entre deux parents, les parties propres des deux côtés sont entières, et l'enfant porte par exemple à la fois les pattes du mouton et les nageoires du serpent. C'est plus chargé qu'avant, à juger sur la planche (`docs/axl/chimera.png`).

![règles de taille comparées](axl/chimera_size_rules.png)
