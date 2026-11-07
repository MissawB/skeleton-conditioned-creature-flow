# Bilan : l'auto-encodeur de champs par os peut-il encore progresser ?

*4 novembre 2026. Ce bilan fait suite à « État de l'art champs par os.md » (3 novembre), écrit après l'essai 8. Les essais 10 à 12 ont depuis appliqué ses pistes 2 à 4. La question posée ici : faut-il encore travailler l'auto-encodeur avant de passer au générateur ?*

## En bref

- **Oui, l'auto-encodeur peut encore nettement progresser, et le chemin le plus court est connu.** Trois sondes sans réentraînement sur l'essai 12 le montrent :
  - **avec 16 ancres au lieu de 8** : 0.184 / 0.005 / 0.132 / 0.280, soit un gain sur les quatre scores. Tous les objectifs sauf lost_far brut sont tenus, et lost_far atteignable (0.228) est sous la barre ;
  - **avec 4 fois plus de points en entrée** : gain léger, 0.203 / 0.008 / 0.147 / 0.293 ;
  - **en optimisant directement les codes d'une créature** (décodeur figé, requêtes de test disjointes) : la précision des requêtes proches passe de 83 % à 91,5 %. Le décodeur sait donc représenter des formes bien meilleures que celles que l'encodeur lui donne.
- **Le diagnostic a changé depuis l'essai 8.**
  - Il ne manque presque plus de morceaux : 63 % des points atteignables perdus sont à seulement 0.03 à 0.05 de la surface générée, et seulement 8 % sont des parties absentes.
  - Ce manque de précision se répartit sur toutes les distances aux os.
  - Il comporte deux biais opposés : la surface est trop gonflée près des os et trop rentrée loin des os.
- **La littérature récente va dans le même sens.**
  - Les VAE de formes les plus précis multiplient les latents ancrés et les lisent localement (MSVS-VAE 2026, LATTICE CVPR 2026).
  - Ils lisent 20 000 points ou plus en entrée (TripoSG, Dora, Hunyuan3D).
  - Le choix entre occupation et SDF pèse peu (ablation de TripoSG).
- **Recommandation, par ordre :**
  1. un essai 13 qui entraîne avec 16 ancres et plus de points en entrée ;
  2. affiner les codes par optimisation, initialisée par l'encodeur, pour fabriquer les cibles du générateur ;
  3. donner à l'encodeur un contexte entre os, avec un petit transformeur sur les codes ;
  4. traiter les deux biais seulement après, s'ils restent.

## 1. Où en est le modèle

Scores de validation (60 créatures, mêmes tirages ; « atteignable » = parmi les points que le plafond exact retrouve) :

| Essai | Changement | out>0.02 | out>0.05 | lost | lost_far | lost_far atteignable |
|---|---|---|---|---|---|---|
| 8 | 80 époques | 0.273 | 0.029 | 0.182 | 0.365 | 0.313 |
| 10 | encodeur ResnetPointnet par os (COAP) | 0.229 | 0.015 | 0.161 | 0.338 | 0.287 |
| 11 | + tirage des requêtes guidé par l'erreur | 0.277 | 0.024 | 0.170 | 0.357 | 0.305 |
| **12** | **essai 10 + 8 latents ancrés par os** | **0.217** | **0.005** | **0.148** | **0.301** | **0.246** |
| *sonde* | essai 12 lu avec 16 384 points en entrée | 0.203 | 0.008 | 0.147 | 0.293 | 0.238 |
| *sonde* | essai 12 lu avec 16 ancres | **0.184** | **0.005** | **0.132** | **0.280** | **0.228** |
| appendage_v1 | modèle de points actuel | 0.595 | 0.157 | 0.246 | 0.289 | — |
| plafond | occupation exacte, même extraction | 0.070 | 0 | 0.064 | 0.119 | — |
| objectif | | < 0.25 | | < 0.18 | ≤ 0.26 | |

**L'essai 11 est un échec instructif.** Garder la moitié des requêtes les plus mal classées a dégradé tous les scores. Ces requêtes se trouvent surtout à la frontière des coques épaissies, là où l'étiquette est ambiguë : le modèle y étale sa surface. Le tirage guidé par l'erreur de Curriculum DeepSDF ne se transpose donc pas à nos étiquettes épaissies.

## 2. Diagnostic mesuré sur l'essai 12

Ces mesures portent sur les nuages sauvegardés (`data/cache/haze/fields_trial12_val.npz`). Les distances sont prises au squelette étendu, appendices compris.

**Les pertes restent plus fortes loin des os, mais elles ne s'y concentrent plus.**

| Distance de la vraie surface à l'os | Part des points | Perdus, essai 10 | Perdus, essai 12 | Part des pertes atteignables (essai 12) |
|---|---|---|---|---|
| 0 – 0.05 | 21 % | 12.0 % | 11.7 % | 12 % |
| 0.05 – 0.10 | 36 % | 12.6 % | 11.8 % | 27 % |
| 0.10 – 0.15 | 25 % | 15.0 % | 13.9 % | 25 % |
| 0.15 – 0.25 | 16 % | 24.5 % | 21.0 % | 27 % |
| 0.25 – 0.35 | 1.5 % | 53.2 % | 43.6 % | 6 % |
| au-delà de 0.35 | 0.8 % | 90.4 % | 87.9 % | 3 % |

- **Les ancres ont surtout aidé loin des os** : de 0.15 à 0.35, la part perdue baisse de 4 à 10 points.
- **Près des os, presque rien n'a changé.** Or 39 % des pertes atteignables sont à moins de 0.10 d'un os. Les « grands volumes lointains » ne sont plus la seule cause.

**C'est un manque de précision, pas des parties absentes.** Parmi les points atteignables perdus, l'écart à la surface générée se répartit ainsi :
- **63 %** entre 0.03 et 0.05, juste au-delà du seuil de 0.03 ;
- **29 %** entre 0.05 et 0.10 ;
- **8 %** au-delà de 0.10, qui correspondent aux vraies parties manquantes.

Côté débris, la moitié des points générés hors surface (out>0.02) ne sont qu'à 0.02 à 0.03 de la vraie surface.

**Les deux biais vont en sens opposés.** Pour chaque point atteignable perdu, j'ai comparé la distance à l'os du vrai point et celle du point généré le plus proche :
- sur l'ensemble des points, la surface générée est **plus loin de l'os** (gonflée) dans 63 % des cas ;
- au-delà de 0.15 de l'os, elle est **plus près de l'os** (rentrée) dans 63 % des cas.

Le modèle épaissit donc les parties fines collées aux os et rabote les grands volumes. Un décalage global du seuil d'extraction ne corrigerait pas les deux à la fois.

**Par créature.**
- 38 créatures progressent de plus de 0.01 sur lost entre les essais 10 et 12, et 6 reculent, dont le poisson 60d8d0b6 (0.10 → 0.15).
- Parmi les 35 créatures qui ont au moins 200 points lointains, 5 dépassent encore un lost_far de 0.4, contre 8 pour l'essai 10.
- Les 4 pires ne bougent presque pas : 8afe1744 (0.63), 6da289b9 (0.58), b7540e85 (0.57) et 6c305cf7 (0.55). Deux d'entre elles (6da289b9, b7540e85) ont 35 à 40 % de leur surface enfouie dans d'autres parties, hors de portée de tout champ d'occupation.

## 3. Trois sondes sans réentraînement

**Sonde 1 : densité d'entrée.**
- Le cache contient 16 384 points de surface par créature, plus 4 096 points d'arêtes, mais l'encodeur n'en lit que 4 096. Avec 50 os, ça fait environ 80 points par os.
- Lu avec 16 384 points, le même modèle gagne un peu partout : out>0.02 passe de 0.217 à 0.203, lost_far de 0.301 à 0.293.
- Un max-pooling reste à peu près stable quand la densité change, donc un modèle *entraîné* sur plus de points devrait gagner davantage.

**Sonde 2 : nombre d'ancres.**
- Les ancres sont tirées par échantillonnage du point le plus éloigné, et chacune résume sa cellule, donc leur nombre peut changer au moment de l'inférence.
- Avec 16 ancres au lieu de 8, lost passe de 0.148 à 0.132 et lost_far de 0.301 à 0.280, sans aucun réentraînement.
- C'est le plus gros gain obtenu à coût nul dans tout le projet.

**Sonde 3 : écart d'amortissement.**
- Pour chacune des 60 créatures de validation, j'optimise ses codes d'os et ses latents d'ancres par Adam (lr 0.01), décodeur figé.
- L'optimisation utilise la moitié paire des requêtes stockées, et le test porte sur la moitié impaire, donc sur des points jamais vus.

| Pas d'optimisation | BCE de test | Précision, requêtes proches | Précision, requêtes de volume |
|---|---|---|---|
| 0 (codes de l'encodeur) | 0.332 | 83.1 % | 98.4 % |
| 50 | 0.197 | 89.3 % | 98.9 % |
| 200 | 0.183 | 91.5 % | 99.2 % |

**Les codes de l'encodeur sont loin du meilleur code que le décodeur sait lire.** C'est l'« écart d'amortissement » (Cremer et al., 2018). La littérature implicite le retrouve : l'optimisation seule du latent, avec le décodeur, dépasse l'encodeur dès 200 pas dans MDIF (ICCV 2021). Mending (2021) initialise le code par l'encodeur puis l'affine.

La conséquence est double :
1. **Le décodeur n'est pas le maillon limitant.** L'encodeur l'est, ainsi que le nombre de latents (sonde 2).
2. **Pour le générateur, l'encodeur ne sert qu'à fabriquer les cibles d'entraînement.** On peut donc affiner ces cibles hors ligne. Le générateur apprendra alors à produire des codes affinés, et l'encodeur ne sera plus utilisé à l'inférence.

**Limite :** cette sonde mesure la précision sur des requêtes, pas les scores de surface. Avant de construire dessus, il faudra la confirmer par une évaluation complète avec codes affinés.

## 4. Ce que dit la littérature

### 4.1 Nombre et placement des latents

- **MSVS-VAE** (Hao et al., arXiv 2607.24436, juillet 2026) est le plus proche de nos ancres.
  - Ses latents sont ancrés sur les voxels actifs de la surface. Chaque requête lit ses K latents les plus proches par un opérateur local, AVS-Conv, dont les poids viennent d'un MLP du décalage relatif.
  - Le budget de latents domine tout le reste : sur Objaverse, la distance moyenne passe de 5.64 (4 000 latents) à 2.42 (10 000), 1.70 (20 000) et 1.40 (40 000).
  - Sa lecture multi-échelle (gros latents pour le contexte, fins pour le détail) apporte 1.69 → 1.40.
- **LATTICE** (Lai et al., CVPR 2026) ancre aussi ses latents (« VoxSet ») sur une grille grossière. Il est entraîné jusqu'à 6 144 jetons puis évalué avec d'autres nombres : c'est ce que fait notre sonde 2.
- **Lightning VecSet** (FlashVDM, 2025) observe que, dans 3DShape2VecSet, chaque requête ne regarde en pratique qu'une dizaine de latents. La lecture locale, comme la nôtre, n'y perd rien.

**Où nous en sommes :** environ J × 9 latents par créature, soit à peu près 270 pour 30 os. C'est un à deux ordres de grandeur sous ces modèles, même si nos créatures sont plus simples que des objets Objaverse.

### 4.2 Densité et choix des points d'entrée

- **TripoSG** (2025) lit 20 480 points de surface, et supervise avec 8 192 requêtes proches, 8 192 de volume et 8 192 sur la surface.
- **Dora** (CVPR 2025) montre qu'un tirage uniforme de l'entrée perd les détails fins. Son tirage aux arêtes vives égale XCube-VAE avec un espace latent au moins 8 fois plus petit.
- **Hunyuan3D 2.0/2.1** ajoute des points d'importance sur les arêtes et les coins, à hauteur d'environ 50 % des points.

**Nous** lisons 4 096 points, dont 25 % d'arêtes. Notre cache contient déjà 16 384 points de surface par créature : passer à plus de points ne demande pas de reconstruire le cache.

### 4.3 Encodeur amorti ou codes optimisés

- **Le principe.** DeepSDF (2019) n'a pas d'encodeur : chaque forme a son code, appris avec le décodeur sous une pénalité L2. 3D-LDM (2022) entraîne ensuite une diffusion sur ces codes optimisés, et la pénalité rend leur distribution plus facile à modéliser.
- **Les risques.** Sans régularisation, l'optimisation d'un code est instable et peut sortir de la variété apprise (Mending, 2021 ; Liu et al., *Lipschitz regularization*, 2022). L'initialisation par l'encodeur et une pénalité de proximité sont les remèdes standards.
- **Le compromis.** Functa et Spatial Functa (2022-2023) ajustent leurs latents par quelques pas d'optimisation méta-appris, puis génèrent dans cet espace. Spatial Functa note que des latents très précis mais non structurés se modélisent mal, et que des latents *spatialement ancrés* se modélisent bien. Nos ancres sont spatiales par construction.

### 4.4 Occupation ou SDF

- **Dans l'ablation du VAE de TripoSG**, sur Objaverse, l'occupation donne un Chamfer de 4.59 et une SDF 4.60. Ajouter une perte de normales et une perte eikonale donne 4.57, avec une cohérence des normales de 0.952 → 0.957. L'écart est faible.
- **MSVS-VAE supervise une SDF tronquée** à τ = 1/128 ≈ 0.008 : c'est l'échelle de notre épaississement (0.008). Il ajoute une phase de réglage fin limitée aux requêtes proches.

Changer de supervision n'est donc pas le levier prioritaire. Une SDF tronquée pourrait en revanche atténuer nos deux biais, car elle donne une cible graduée au lieu d'une frontière binaire. C'est une hypothèse, non mesurée.

### 4.5 Tirage des requêtes et pertes

- **Curriculum DeepSDF** (2020) pondère l'erreur selon la difficulté, mais sur une SDF dont les étiquettes ne sont pas épaissies. Notre essai 11 montre que, sur des coques épaissies, insister sur les requêtes ambiguës nuit.
- **Le réglage fin sur les requêtes proches** (MSVS-VAE) va dans l'autre sens : il garde les requêtes près de la surface, sans les choisir selon l'erreur.

## 5. Ce qui est écarté

| Piste | Raison |
|---|---|
| Suréchantillonnage des appendices au-delà de ×4 | essai 9 = essai 8 (saturé) |
| Tirage guidé par l'erreur | essai 11 : tous les scores reculent |
| Passer à l'UDF ou au 3PSDF | coûteux, gain incertain sur les nappes (rapport du 3 novembre) |
| Passer de l'occupation à la SDF pour la précision | écart faible dans l'ablation de TripoSG ; à réserver aux deux biais |
| Viser 0 sur 6da289b9 et b7540e85 | surfaces enfouies, hors de portée de l'occupation exacte |

## 6. Ce que j'en conclus (avis du rédacteur)

| Ordre | Piste | Ce qu'elle vise | Coût | Réussite si |
|---|---|---|---|---|
| 1 | **Essai 13 : 16 ancres (voire 24) + 8 192 à 16 384 points en entrée, entraînés** | budget de latents et densité (sondes 1 et 2) | Faible en code. Mémoire à mesurer : l'encodeur grossit avec le nombre de points, d'où un micro-batch de 4 probable. Environ 3 à 4 h sur Kaggle | dépasse la sonde à 16 ancres (lost_far < 0.28), lost_far brut vers 0.26 |
| 2 | **Codes affinés pour les cibles du générateur** : encodeur puis 50 pas d'optimisation, avec une pénalité qui garde les codes près de ceux de l'encodeur | écart d'amortissement (sonde 3) | Faible pour la mesure (évaluation complète avec codes affinés). Moyen pour l'appliquer aux créatures d'entraînement : 2 003 dans le cache de champs actuel, 50 pas chacune, temps à mesurer | les scores de surface suivent la précision des requêtes, et le générateur apprend ces codes aussi bien que ceux de l'encodeur |
| 3 | **Contexte entre os dans l'encodeur** : 2 couches d'attention sur les codes de la créature après le pooling | même écart, mais réduit à la source, à l'inférence aussi | Moyen (architecture, 3 à 4 h sur Kaggle) | réduit l'écart de la sonde 3 de moitié |
| 4 | Les deux biais : une SDF tronquée (τ ≈ 0.008), ou la pondération des classes revue | gonflement près des os, rabotage loin | Moyen | si les biais restent après 1 à 3 |

Je recommande de **lancer d'abord l'essai 13** : il prolonge directement la sonde la plus rentable et ne change presque pas de code. **La mesure de la piste 2 peut se faire en parallèle, en local** : c'est une évaluation, pas un entraînement. Elle décidera de la façon dont le générateur sera entraîné.

**Il n'est pas raisonnable de continuer indéfiniment avant le générateur.** Après les pistes 1 et 2, la représentation sera fixée : code d'os, N ancres et éventuellement des codes affinés. Le générateur devra produire ces ancres, positions comprises. C'est le vrai risque restant, et ces mesures ne le testent pas.

## 7. Résultats des pistes 1 et 2 (ajout du 4 novembre)

| Modèle | out>0.02 | out>0.05 | lost | lost_far | lost_far atteignable |
|---|---|---|---|---|---|
| Essai 12 | 0.217 | 0.005 | 0.148 | 0.301 | 0.246 |
| **Essai 13** (16 ancres, 8 192 points, entraîné) | **0.176** | 0.007 | **0.125** | **0.259** | **0.204** |
| **Essai 13, codes affinés** (50 pas, pénalité 1.0) | **0.097** | **0.0007** | **0.106** | **0.214** | **0.124** |
| plafond | 0.070 | 0 | 0.064 | 0.119 | — |
| objectif | < 0.25 | | < 0.18 | ≤ 0.26 | |

**Piste 1 : l'essai 13 atteint les trois objectifs avec l'encodeur seul**, lost_far de justesse (0.259 pour 0.2606). Il dépasse la sonde à 16 ancres (0.280), comme prévu.

**Piste 2 : le gain mesuré sur les requêtes se retrouve dans les scores de surface.**
- **Choix de la pénalité.** Sur 15 créatures et des requêtes disjointes, le poids 1.0 donne la meilleure BCE de test (0.158, contre 0.251 pour l'encodeur et 0.169 sans pénalité), la même précision (91.5 %) et une dérive de 0.17 écart-type, contre 0.42 sans pénalité.
- **Par créature.** 32 créatures progressent de plus de 0.01 sur lost et 9 reculent. Les grands volumes gagnent le plus (6c305cf7 0.45 → 0.22, 75dc8adc 0.31 → 0.13, 8afe1744 0.55 → 0.36), et le poisson 60d8d0b6 passe de 0.11 à 0.02.
- **Reculs.** Les créatures aux surfaces enfouies reculent encore (b7540e85 0.63 → 0.67, 6da289b9 0.56 → 0.64). Deux créatures propres reculent aussi, ce qui reste à expliquer : d4b2996f (0.04 → 0.16) et 8ee96c8c (0.00 → 0.06).

**Limites.**
- Les codes affinés utilisent les étiquettes de la créature elle-même. Ces scores mesurent la qualité des *cibles* d'un générateur, pas ce qu'il produira.
- L'auto-encodeur a été entraîné sur 2 003 créatures seulement. Rien ne dit encore qu'il se comporte aussi bien sur la diversité complète du jeu (40 218 créatures).
- Le lost_far de l'essai 13 ne dépasse l'objectif que de 0.002, sur 60 créatures : cet écart seul ne prouve rien.

**Mise à jour de la recommandation.** La représentation peut être figée : code d'os et 16 ancres, issus de l'essai 13, avec codes affinés comme cibles. La piste 3 (contexte entre os) n'est plus nécessaire pour tenir les objectifs. Le risque restant est le générateur, qui doit apprendre ces codes.

## Sources

- Hao et al., *MSVS-VAE: Multi-Scale Anchored VecSet for High-Fidelity 3D Reconstruction*, arXiv 2607.24436, 2026 — https://arxiv.org/abs/2607.24436
- Lai et al., *LATTICE: Democratize High-Fidelity 3D Generation at Scale*, CVPR 2026 — https://arxiv.org/abs/2512.03052
- Lai et al., *Unleashing Vecset Diffusion Model for Fast Shape Generation* (FlashVDM / Lightning VecSet), 2025 — https://arxiv.org/abs/2503.16302
- Li et al., *TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models*, 2025 — https://arxiv.org/abs/2502.06608
- Chen et al., *Dora: Sampling and Benchmarking for 3D Shape Variational Auto-Encoders*, CVPR 2025 — https://arxiv.org/abs/2412.17808
- Tencent Hunyuan3D Team, *Hunyuan3D 2.0*, 2025 — https://arxiv.org/abs/2501.12202 ; *Hunyuan3D 2.1*, 2025 — https://arxiv.org/abs/2506.15442
- Park et al., *DeepSDF: Learning Continuous Signed Distance Functions*, CVPR 2019 — https://arxiv.org/abs/1901.05103
- Nam et al., *3D-LDM: Neural Implicit 3D Shape Generation with Latent Diffusion Models*, 2022 — https://arxiv.org/abs/2212.00842
- Chen et al., *Multiresolution Deep Implicit Functions* (MDIF), ICCV 2021, supplément — https://openaccess.thecvf.com/content/ICCV2021/supplemental/Chen_Multiresolution_Deep_Implicit_ICCV_2021_supplemental.pdf
- Duggal et al., *Mending Neural Implicit Modeling for 3D Vehicle Reconstruction in the Wild*, 2021 — https://arxiv.org/abs/2101.06860
- Liu et al., *Learning Smooth Neural Functions via Lipschitz Regularization*, 2022 — https://arxiv.org/abs/2202.08345
- Bauer et al., *Spatial Functa: Scaling Functa to ImageNet Classification and Generation*, 2023 — https://arxiv.org/abs/2302.03130
- Mescheder et al., *Occupancy Networks*, CVPR 2019 — https://arxiv.org/abs/1812.03828
- Duan et al., *Curriculum DeepSDF*, ECCV 2020 — https://arxiv.org/abs/2003.08593
- Cremer, Li, Duvenaud, *Inference Suboptimality in Variational Autoencoders*, ICML 2018 — https://arxiv.org/abs/1801.03558
- Rapport précédent : `reports/État de l'art champs par os.md` (3 novembre 2026), pour NASA, LEAP, PTF, COAP, 3DILG, 3DShape2VecSet, Mosaic-SDF, 3PSDF, les UDF et Objaverse++.

## Fusion directe relue par l'auto-encodeur (2026-11-05)

Fusion directe des champs parents, puis nuage relu par l'encodeur de l'essai 14 sur le squelette de l'enfant, sans affinage. Planche : 6 couples et 3 trios, 2 lancers Kaggle.

- Sans masque, les articulations vides du squelette fusionné (104 contre 46 pour un chien à 100/0) découpent le champ, même sur le nuage réel du parent. Les articulations portant moins de 16 points sont donc masquées.
- Avec masque : les morceaux flottants se referment et les silhouettes tiennent, mais des parois intérieures restent et les parents sont collés, pas fondus. Le renard à 100/0 est coupé en deux, cause non établie.
- Corrélation poids / part perçue : 0,949 relue, 0,958 directe. Parent dominant des trios inchangé.

Test CPU de l'enveloppe extérieure (remplissage des cavités fermées, 3 couples, résolution 128, parents sans affinage) : presque aucun changement visible, les parois intérieures ne sont pas des cavités fermées. Code retiré. La coupure du renard à 100/0 reste avec des seuils de masque de 4 et 1 point : le seuil n'en est pas la cause.

## Générateur de codes : contrôles du 6 novembre (GPU local)

| Essai | out>0.02 | out>0.05 | lost | lost_far | Reconnaissance |
|---|---|---|---|---|---|
| 6 grands squelettes, 256 × 6, 6 000 pas : généré | 0,592 | 0,092 | 0,332 | 0,360 | 100 % (sans valeur sur 6) |
| 6 grands squelettes : cibles | 0,439 | 0,025 | 0,258 | 0,288 | 100 % |
| 100 créatures, 256 × 6, environ 6 250 pas : généré | 0,890 | 0,644 | 0,631 | 0,706 | 60 % |
| 100 créatures, 384 × 8, mêmes pas : généré | 0,813 | 0,441 | 0,519 | 0,571 | 93 % |
| 100 créatures : cibles | 0,308 | 0,0009 | 0,134 | 0,191 | 100 % |

La règle d'arrêt (`lost` à moins de 1,5 fois les cibles, reconnaissance d'au moins 95 %) reste non tenue : le rapport vaut 3,87. Les créatures se reconnaissent mais restent bosselées. La perte descendait encore quand le taux d'apprentissage est arrivé à zéro. Le test sur 6 créatures avait environ 16 fois plus de pas par créature : la durée d'entraînement est donc une explication aussi plausible que la capacité.

## Piste B : essai 15, ancres plus petites (6 et 7 novembre, GPU local)

Essai 14 avec 8 ancres de 32 valeurs et une pénalité de 0,001 sur le carré moyen des codes et des latents : 384 valeurs par os contre 1 152.

| Créatures de test, codes affinés | out>0.02 | out>0.05 | lost | lost_far |
|---|---|---|---|---|
| Essai 14 | 0,145 | 0,0016 | 0,128 | 0,154 |
| Essai 15 | 0,167 | 0,0022 | 0,145 | 0,176 |

Tous les objectifs restent tenus. Les détails fins s'adoucissent et les ailes de chauve-souris se déchirent davantage.

| Mêmes 100 créatures, générateur 384 × 8, 1 000 époques | out>0.02 | out>0.05 | lost | lost_far | Reconnaissance |
|---|---|---|---|---|---|
| Sur les cibles de l'essai 14 : généré | 0,813 | 0,441 | 0,519 | 0,571 | 93 % |
| Sur les cibles de l'essai 15 : généré | 0,564 | 0,067 | 0,277 | 0,335 | 100 % |
| Cibles de l'essai 15 | 0,314 | 0,0022 | 0,149 | 0,213 | 100 % |

Le rapport de `lost` passe de 3,87 à 1,86 : la règle d'arrêt (1,5) reste non tenue de peu, la reconnaissance passe (au moins 95 %). Le test mémorise des créatures vues : il ne dit rien des créatures nouvelles ni de la fusion des chimères.
