# Appendices externes (ailes, antennes, cornes, formes typées) : état de l'art

Date : 2026-10-28. Ce rapport fait suite à l'essai court du modèle à jetons (`docs/resultats.md`, « Modèle à jetons de forme : essai court »).

## Le problème, mesuré

- `axl_v4` perd 11 % des points réels à moins de 0.05 du squelette, mais 52 % au-delà de 0.25. Même les os de 1 à 20 points sont couverts à 100 % en médiane : **le modèle sait habiller les os, il perd ce qui n'en a pas**.
- Beaucoup de rigs n'ont aucun os pour les appendices. L'insecte de test, par exemple, est monté sur un squelette humanoïde Mixamo, et ses ailes sont rattachées au bassin.
- Les 32 jetons de forme ne gagnent que 10 points (57 → 47 %) à budget égal. La planche reste presque identique (antennes absentes, tête du robot ronde), et le squelette est délaissé : la sensibilité tombe à 0.07.

Deux causes probables, que la littérature recoupe :
1. **Échantillonnage** : les nuages sont tirés au prorata de la surface. Une antenne n'y a qu'une poignée de points.
2. **Conditionnement** : rien ne dit au modèle *où* se trouve un appendice. Un code global, même en jetons, doit tout décrire de mémoire.

## Les familles de solutions

### 1. Échantillonner davantage les zones fines ou saillantes

- **Dora** (CVPR 2025) montre que l'échantillonnage uniforme des surfaces, à l'entraînement d'un VAE de forme, fait perdre les détails géométriques. Sa parade : un *sharp edge sampling* qui favorise les zones complexes, combiné à une double attention croisée (une branche pour les points saillants, une pour les points uniformes). Il reconstruit aussi bien que XCube-VAE, qui est dense, avec un espace latent au moins 8 fois plus petit. Il propose aussi un banc d'essai trié par complexité, car un Chamfer moyen sur des formes au hasard masque ces pertes.
- Un article sur l'initialisation de 3DGS pondère l'échantillonnage par volume^(2/3) plutôt que par l'aire. Mais son but est inverse du nôtre : éviter que les structures fines, comme des feuilles, ne soient *sur*-représentées.
- **Pour nous** : c'est peu coûteux. Il faut reconstruire le cache avec une part de points tirés selon la finesse locale ou la distance au squelette, ou au moins rééchantillonner à l'entraînement en favorisant les points rares. La pondération de la perte que nous avons essayée en est une forme faible : elle repondère des points déjà rares, elle n'en ajoute pas.

### 2. Donner des os aux appendices (re-rigging)

- **Rigging automatique sans gabarit**, sur toutes catégories :
  - **RigAnything** (Adobe, 2025) prédit articulations et topologie de façon autorégressive, sans modèle de catégorie ;
  - **UniRig** (2025) vise explicitement les topologies non standard, des personnages d'anime aux structures organiques complexes ;
  - **Puppeteer** (2025) est entraîné sur une version étendue d'Articulation-XL (59 400 modèles riggés) ;
  - **MagicArticulate**, à l'origine d'Articulation-XL, est de la même famille.
  Aucun ne publie, dans ce que j'ai trouvé, de mesure propre aux queues, ailes ou antennes : c'est à vérifier sur nos données.
- **Squelettes géométriques classiques**, sans apprentissage : le *L1-medial skeleton* (Huang et al., SIGGRAPH 2013) contracte directement un nuage de points brut, sans normales, vers un squelette courbe. Le flux de courbure moyenne (Tagliasacchi et al., 2012) fait de même sur un maillage. Les deux donnent l'axe d'une antenne ou le long d'une aile, gratuitement, sur le CPU.
- **Pour nous** : c'est la piste qui exploite ce qui marche déjà (le modèle habille très bien les os).
  - **Principe** : ajouter au rig existant des os pour les régions loin du squelette, soit par un squelette courbe géométrique restreint à ces régions, soit par un rigger appris.
  - **Effets attendus** :
    - les appendices passent du régime « 52 % perdus » au régime « 11 % perdus » ;
    - le code de forme a moins à décrire, donc le squelette redevient utile, ce qui corrige la sensibilité à 0.07 ;
    - pour les chimères, une antenne devient une branche du squelette, qu'on peut garder, raccourcir ou retirer d'un bloc. C'est la règle « logique » de l'utilisateur.
  - **Coûts** : un traitement des 42 000 créatures, des poids de peau à recalculer pour les nouveaux os (pour l'augmentation), et l'augmentation par le squelette à vérifier sur ces os ajoutés.

### 3. Des latents ancrés dans l'espace

- **3DShape2VecSet** (2023), la base des grands modèles 3D actuels, propose deux encodeurs : des requêtes apprises, comme nos jetons, ou des requêtes prises parmi les points d'entrée sous-échantillonnés par FPS. Dora et la plupart des successeurs prennent la seconde. Chaque latent est alors attaché à une région de la forme.
- **TRELLIS** (2024) attache un trait à chaque voxel occupé. Les positions décrivent la structure grossière, les traits le détail. Cela permet des éditions locales : VoxHammer remplace des latents par région sans réentraînement.
- **Pour nous** : des jetons ancrés captent mieux le détail local que des requêtes apprises, qui se partagent tout le nuage. Mais deux créatures n'ont plus leurs jetons aux mêmes endroits : le mélange demande alors une correspondance entre régions. C'est le revers à peser pour les chimères.

### 4. Des latents par parties

- **SALAD** (2023, sur SPAGHETTI) décrit chaque partie par un vecteur de placement (extrinsèque) et un vecteur de forme (intrinsèque). Cela permet le **mélange de parties sans réentraînement**.
- **DiffFacto** (2023) modélise séparément le style des parties et leur configuration (source secondaire, non vérifiée).
- **PartCrafter** (NeurIPS 2025) donne à chaque partie son propre jeu de jetons, avec une attention hiérarchique dans la partie et entre les parties.
- **OmniPart** (2025) prédit d'abord les boîtes des parties, puis leurs latents. **SPLICE** (2025) code chaque partie par une forme et une pose.
- Il faut des parties dans les données : **PartField** (NVIDIA, ICCV 2025) segmente n'importe quel maillage en parties hiérarchiques, en une seule passe, sans gabarit ni étiquette. Ses traits restent cohérents d'une forme à l'autre, ce qui permet aussi des correspondances.
- **Pour nous** : c'est l'architecture la plus proche de la règle des chimères (une partie se garde, se réduit ou se retire), mais c'est aussi le plus gros chantier. Elle relève plutôt de l'étape des chimères. PartField pourrait aussi servir dès maintenant à repérer les appendices dans les données (piste 2).

## Ce que j'en conclus (avis du rédacteur)

| piste | ce qu'elle corrige | coût | lien avec les chimères |
|---|---|---|---|
| 2. Os pour les appendices | la cause principale mesurée ; le squelette délaissé | moyen (traitement du cache, poids de peau) | fort : une partie = une branche du squelette |
| 1. Échantillonnage des parties fines | le manque de points | faible | neutre |
| 3. Jetons ancrés (FPS) | le détail local | faible à moyen | à peser : mélange plus difficile |
| 4. Latents par parties (+ PartField) | la logique des parties | élevé | le plus fort, mais c'est l'étape suivante |

**Ordre proposé** :
1. **Piste 2**, avec le squelette géométrique (L1-medial) restreint aux régions à plus de 0.25 du rig existant. C'est gratuit, ça tourne sur le CPU et c'est mesurable tout de suite. Un rigger appris (Puppeteer, UniRig) vient en second, après vérification de sa licence et de son coût.
2. **Combinée à la piste 1**, pour que les nouveaux os aient assez de points à habiller.
3. **Mesure avec le protocole existant**, au même budget : les points perdus loin du squelette *d'origine*, pour comparer honnêtement. La piste 3 vient seulement si cela ne suffit pas. La piste 4 attend l'étape des chimères.

## Sources

- [Dora: Sampling and Benchmarking for 3D Shape Variational Auto-Encoders (arXiv 2412.17808, CVPR 2025)](https://arxiv.org/pdf/2412.17808), [page du projet](https://aruichen.github.io/Dora)
- [3DShape2VecSet (arXiv 2301.11445)](https://arxiv.org/pdf/2301.11445)
- [Representing 3D Shapes With 64 Latent Vectors (arXiv 2503.08737)](https://arxiv.org/pdf/2503.08737)
- [Memorization in 3D Shape Generation (arXiv 2512.23628)](https://arxiv.org/pdf/2512.23628)
- [Diffusion Models are Secretly Zero-Shot 3DGS Harmonizers (arXiv 2503.06740)](https://arxiv.org/pdf/2503.06740)
- [RigAnything (arXiv 2502.09615)](https://arxiv.org/pdf/2502.09615v2)
- [UniRig (arXiv 2504.12451)](https://arxiv.org/abs/2504.12451?context=cs)
- [Puppeteer: Rig and Animate Your 3D Models (arXiv 2508.10898)](https://arxiv.org/html/2508.10898v1)
- [Revue des riggers sans gabarit (arXiv 2605.13129)](https://arxiv.org/pdf/2605.13129)
- [L1-medial skeleton of point cloud (Huang et al., 2013)](https://www2.cs.sfu.ca/~haoz/pubs/huang_sig13_l1skel.pdf)
- [Extraction de squelettes depuis des nuages, CGF 2020](https://graphics.cs.uh.edu/wp-content/uploads/papers/2020/2020-CGF-SkeletonExtraction.pdf)
- [SALAD: Part-Level Latent Diffusion (arXiv 2303.12236)](https://arxiv.org/pdf/2303.12236)
- [PartCrafter (NeurIPS 2025)](https://neurips.cc/virtual/2025/poster/120299)
- [Part-level 3D Generation Methods (synthèse, DiffFacto)](https://www.emergentmind.com/topics/part-level-3d-generation)
- [OmniPart (arXiv 2507.06165)](https://arxiv.org/pdf/2507.06165)
- [SPLICE: Part-Level 3D Shape Editing (arXiv 2512.04514)](https://arxiv.org/html/2512.04514v1)
- [Structured 3D Latents / TRELLIS (arXiv 2412.01506)](https://arxiv.org/html/2412.01506v2)
- [VoxHammer (synthèse, arXiv 2508.19247)](https://www.emergentmind.com/papers/2508.19247)
- [PartField (arXiv 2504.11451, ICCV 2025)](https://arxiv.org/pdf/2504.11451v1), [page NVIDIA](https://research.nvidia.com/labs/toronto-ai/partfield-release)
