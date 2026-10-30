# État de l'art : les pistes pour améliorer la machine à chimères

Date : 2026-10-30.

**Question.** La direction retenue est celle des champs d'occupation attachés aux os (branche `feat/bone-fields`, essai 2 en cours). Que dit la littérature sur tout ce qui vient **après** l'auto-encodeur par os ? Il s'agit de :
- générer les codes des os ;
- raccorder les champs sans couture ;
- garder les arêtes vives jusqu'au maillage ;
- produire des chimères ;
- tenir dans le navigateur ;
- entraîner moins cher.

**Ce que ce document ne refait pas :**
- les données, l'augmentation, le couplage OT, les encodeurs de squelette, la composition de modèles et le navigateur en général ([`docs/etat-de-l-art.md`](../docs/etat-de-l-art.md)) ;
- le choix de la représentation nette ([`État de l'art représentations nettes.md`](État%20de%20l'art%20représentations%20nettes.md)) ;
- les appendices ([`État de l'art appendices externes.md`](État%20de%20l'art%20appendices%20externes.md)).

**Contraintes rappelées :**
- Le squelette guide la forme, et les chimères se font par fusion de squelettes. Les parties sont entières, sans débris.
- L'entraînement tient sur une RTX 4060 (8 Go) et le quota Kaggle gratuit.
- La génération tourne dans le navigateur.

**Flow matching ou diffusion ?** La question a été posée avant ce rapport, et la réponse ne change pas : on garde le flow matching. Score matching, diffusion et flow matching à chemin gaussien sont la même famille, à une pondération en `t` près. Surtout, le couplage OT par forme, qui a réglé le flou des nuages, n'existe pas en diffusion, où le bruitage doit rester indépendant des données. Les vrais leviers sont ailleurs, et ce sont ceux de ce document.

## 1. Générer les codes des os : un transformeur sur un ensemble de latents par partie

**Ce qui existe.**
- **SALAD** pose la recette de base : une diffusion latente par partie, en cascade, sur des représentations implicites par partie. Les auteurs notent qu'un simple MLP sur les latents concaténés travaille en très grande dimension et ignore que les parties forment un ensemble sans ordre ([arXiv 2303.12236](https://arxiv.org/pdf/2303.12236)).
- **PartCrafter** (NeurIPS 2025) donne à chaque partie son propre jeu de jetons latents, en nombre variable. Une attention hiérarchique fonctionne à la fois dans chaque partie et entre les parties, et toutes les parties sont débruitées ensemble ([arXiv 2506.05573](https://arxiv.org/abs/2506.05573v1)). CoPart suit la même idée avec des « latents de partie contextuels » ([arXiv 2507.08772](https://arxiv.org/abs/2507.08772)).
- **GEM3D** génère d'abord un squelette médial par diffusion, puis la surface par des fonctions implicites à support local conditionnées par ce squelette. C'est le travail le plus proche de notre schéma « squelette, puis champs locaux » ([arXiv 2402.16994](https://arxiv.org/abs/2402.16994v2)).
- **AniGen** (SIGGRAPH 2026, VAST/Tripo) génère ensemble la forme, le squelette et la peau, sous forme de champs partagés. Le pipeline compte deux étapes de flow matching, d'abord un échafaudage clairsemé puis la géométrie dense. Un « champ de peau dual » rend le réseau indépendant du nombre d'articulations ([arXiv 2604.08746](https://arxiv.org/abs/2604.08746)). Il part d'une image, pas d'un squelette donné.
- **Hunyuan3D-Omni** accepte une pose squelettique (les points de départ des os) comme contrôle d'un modèle de 3,3 milliards de paramètres, avec environ 10 Go de VRAM ([emergentmind](https://www.emergentmind.com/papers/2509.21245), [carte HF](https://huggingface.co/7ser1324/Hunyuan3D-Omni)). Ces chiffres viennent de sources secondaires, non vérifiées sur l'article. Le modèle est inutilisable dans le navigateur, mais il montre que le contrôle par os se fait dans les grands générateurs.

**Le vide.** Aucun travail trouvé ne génère des champs implicites **par os** à partir d'un squelette arbitraire, pour des créatures. La combinaison reste originale, comme le constatait déjà le rapport sur les représentations.

**Pour nous :**
- **(+)** La forme naturelle est un **jeton par os** : le code de l'os est la cible, et la géométrie de l'os (positions, repère local, longueur) est le conditionnement. Le transformeur sur les jetons d'os de `CreatureDiT` existe déjà. C'est la recette PartCrafter, avec un jeu de jetons par os au lieu d'un jeu par partie.
- **(+)** L'objet généré devient minuscule : quelques dizaines d'os × une petite dimension, au lieu de 2048 à 8192 points. L'entraînement et l'échantillonnage sont beaucoup moins chers (mon estimation, à mesurer).
- **(−) Attention, le couplage OT change de nature.** Il a résolu le flou parce que les points forment un ensemble sans ordre : sans appariement, les trajectoires se croisaient et la cible était bruitée. Les codes d'os, eux, sont rangés par os, donc il n'y a plus de permutation à apparier. Le couplage indépendant est la norme en diffusion latente. Si un bruit de cible réapparaît, la solution connue est l'OT par minibatch, pas l'OT par forme. C'est à mesurer, pas à supposer.
- **(−)** C'est un code par os sans code global : le piège d'`axl_v4` est évité par construction. Mais la cohérence d'ensemble (même « style » pour toutes les pattes) doit venir de l'attention entre jetons. PartCrafter montre que l'attention hiérarchique suffit pour des objets, rien ne le montre encore pour des créatures.

## 2. Raccorder les champs sans couture

**Ce qui existe.**
- **PartSDF** compose les parties par un minimum dur sur leurs SDF. Chaque partie a son latent et sa pose, et le résultat est sans couture à ce niveau ([arXiv 2502.12985](https://arxiv.org/html/2502.12985v3)).
- **COAP** découpe un corps articulé en parties locales, avec un encodeur par partie **qui regarde aussi les parties voisines**. Cette représentation gère les auto-intersections ([CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Mihajlovic_COAP_Compositional_Articulated_Occupancy_of_People_CVPR_2022_paper.html)).
- **Le mélange implicite classique** confine le lissage à la zone de recouvrement et garde une union nette ailleurs ([Bernhardt et al.](https://researchportal.bath.ac.uk/en/publications/implicit-blending-revisited/)). Les reconstructions récentes par SDF locaux mélangent aussi par une pondération faite à la main dans le recouvrement ([arXiv 2501.08577](https://arxiv.org/pdf/2501.08577)).
- Je n'ai trouvé **aucun article de 2025-2026 qui apprend le mélange lui-même**. Le min ou un recouvrement pondéré à la main reste la pratique.

**Pour nous :**
- **(+)** Le max lissé sur les articulations les plus proches, déjà codé dans `models/bone_fields.py`, est dans la norme.
- **(+)** L'idée de COAP est la plus directement réutilisable : donner au code d'un os l'information de ses **voisins immédiats**, que la conception citait déjà comme option. C'est la réponse documentée aux raccords (épaule, cou).
- **Piste peu coûteuse :** confiner le lissage aux zones où deux os se recouvrent vraiment, comme Bernhardt, pour ne pas épaissir les espaces entre deux antennes. Une température de lissage par articulation, apprise ou dépendant de la distance entre os, irait dans ce sens (mon idée, non publiée sous cette forme).

## 3. Garder les arêtes vives jusqu'au maillage

**Ce qui existe.**
- **Le marching cubes ne capte pas les arêtes vives**, parce que ses sommets restent sur les arêtes de la grille. Le dual contouring les capte mais n'est pas différentiable. **FlexiCubes** reprend un dual marching cubes et laisse chaque sommet se déplacer dans sa cellule, avec des paramètres appris par différentiation ([arXiv 2308.05371](https://arxiv.org/abs/2308.05371v1)).
- **SparseFlex** (ICCV 2025) associe FlexiCubes à des voxels clairsemés jusqu'à 1024³. Il représente les **surfaces ouvertes** en élaguant les voxels près des bords ouverts, sans passer par une version étanche qui détruit les détails fins ([arXiv 2503.21732](https://arxiv.org/abs/2503.21732)).
- **SharpNet** (2026) ajoute à l'entrée d'un réseau implicite une fonction auxiliaire qui marque les arêtes voulues. Il retrouve ainsi arêtes et coins (discontinuités C0) que les autres méthodes lissent ([arXiv 2601.19683](https://www.arxiv.org/pdf/2601.19683)).

**Pour nous :**
- **(+)** Si le champ appris est net mais que le marching cubes arrondit les coins du cube du robot, le défaut vient de l'extraction, pas du modèle. Le dual contouring, ou à défaut un marching cubes plus fin autour des coins, se teste sans réentraîner. **C'est à séparer dans l'évaluation de l'essai 2** : comparer le plafond (occupation exacte avec marching cubes) au même plafond avec le dual contouring.
- **(+)** Les ailes et les antennes en feuille simple sont aujourd'hui épaissies d'une coque τ. SparseFlex montre qu'on peut garder des surfaces ouvertes, mais au prix d'un pipeline par voxels clairsemés et rendu. C'est trop lourd pour maintenant, à garder si l'épaississement abîme les ailes.
- **(−)** SharpNet suppose que l'on sait **où** sont les arêtes. Pour nous, il faudrait les prédire. C'est une piste de recherche, pas une brique prête.

## 4. Le navigateur : le coût passe du générateur au décodeur

**Ce qui existe.**
- **Le marching cubes en compute shader WebGPU** traite une grille de 256³ en temps réel sur des SDF écrites à la main, sans retour vers le CPU ([Cinevva, 2026](https://app.cinevva.com/blog/2026-02-25-open-world-browser-part-07-marching-cubes), d'après le dépôt de Will Usher ; [webgpu-experiments](https://github.com/Twinklebear/webgpu-experiments)).
- **ONNX Runtime Web avec WebGPU** est stable depuis la version 1.17 ([blog Microsoft](https://opensource.microsoft.com/blog/2024/02/29/onnx-runtime-web-unleashes-generative-ai-in-the-browser-using-webgpu/)). Je n'ai trouvé aucune mesure sérieuse sur GPU intégré. Pour les petits modèles, les transferts peuvent rendre WebGPU plus lent que WASM ([SitePoint](https://www.sitepoint.com/webgpu-vs-webasm-transformers-js/)).
- **Échantillonnage en un pas :**
  - **MeanFlow** (NeurIPS 2025, oral) apprend la vitesse moyenne sur un intervalle plutôt que la vitesse instantanée. Il atteint un FID de 3,43 en un pas sur ImageNet 256, sans distillation ni pré-entraînement ([arXiv 2505.13447](https://arxiv.org/abs/2505.13447v1)).
  - **Les shortcut models** coûtent environ 16 % de calcul d'entraînement en plus, en une seule passe, et divisent le coût d'inférence d'un ordre de grandeur. Il reste un écart de qualité entre un pas et plusieurs ([arXiv 2410.12557](https://arxiv.org/pdf/2410.12557)).

**Pour nous :**
- **(+)** Avec des codes par os, le générateur ne manipule que quelques dizaines de jetons : même 10 pas d'Euler devraient être rapides. **Le goulot devient le décodeur**, interrogé sur toute une grille (262 000 requêtes à 64³).
- **(+)** La localité des champs par os est un atout : chaque point de la grille n'interroge que les k os les plus proches, et on n'évalue finement que près des os (grille grossière, puis affinage là où le signe change). C'est la seule voie réaliste vers 1-2 s sur le GPU intégré (mon estimation). Ce point mérite une mesure dès que l'essai 2 a un décodeur.
- **(−)** MeanFlow et les shortcut models ne valent la peine que si le générateur reste coûteux. Avec des codes par os, c'est peu probable. **Priorité basse.**

## 5. Les chimères : mélanger des codes de parties

**Ce qui existe.**
- **PartSDF** interpole deux formes en interpolant linéairement les latents des parties et en interpolant les rotations par slerp. La structure en parties reste cohérente tout au long du chemin ([arXiv 2502.12985](https://arxiv.org/pdf/2502.12985)).
- **SP-GAN** interpole seulement les latents des parties choisies, ce qui donne un mélange partie par partie ([arXiv 2108.04476](https://arxiv.org/pdf/2108.04476)). PartNeRF fournit des scripts de mélange et d'interpolation de parties, sur des véhicules et des avions, pas sur des créatures ([GitHub](https://github.com/ktertikas/part_nerf)).
- **Composer deux modèles :** Du et al. montrent que l'échec de la composition vient de l'échantillonneur, pas du modèle. Des pas de correction de type MCMC (Langevin à niveau de bruit fixe) rétablissent la composition ([arXiv 2302.11552](https://arxiv.org/abs/2302.11552)). Je n'ai trouvé aucune version pour le flow matching.

**Pour nous :**
- **(+)** Les champs par os rendent la règle des chimères exprimable : « à 90 % d'insecte, les antennes sont complètes ; à 10 %, il n'en reste rien ». Un os présent ou absent donne un champ présent ou absent. On évite le cas des nuages, où un poids intermédiaire laissait des débris.
- **(+)** Le mélange se fait à deux niveaux. Le squelette fusionné décide **quelles** parties existent (la correspondance entre topologies reste le problème ouvert noté dans `docs/etat-de-l-art.md` §5). Ensuite, le générateur produit des codes cohérents pour ce squelette, au lieu d'interpoler des codes à la main.
- **(−)** Interpoler directement des codes d'os entre deux parents, à la PartSDF, suppose qu'ils vivent dans un espace lisse. Un auto-encodeur sans régularisation ne le garantit pas : il faudra vérifier la régularité de l'espace latent (KL légère ou bruit sur les codes) avant d'y compter.

## 6. Entraîner moins cher

**Ce qui existe.**
- **Tirage des temps logit-normal** (SD3) : l'entraînement se concentre sur les temps intermédiaires, et ce tirage bat le tirage uniforme du rectified flow ainsi que les bases EDM et LDM ([arXiv 2403.03206](https://arxiv.org/pdf/2403.03206)).
- **REPA** aligne les états cachés des premiers blocs du transformeur sur les traits d'un encodeur pré-entraîné : 17,5 fois moins d'itérations sur SiT-XL/2 ([ICLR 2025](https://iclr.cc/virtual/2025/oral/31896)). sREPA aligne la géométrie relationnelle des traits plutôt que les points un à un ([arXiv 2605.16949](https://arxiv.org/abs/2605.16949)). Aucune version 3D trouvée.

**Pour nous :**
- **(+)** Le tirage des temps est un réglage d'une ligne. Sur les nuages, `late_t_prob` (plus de poids près de `t = 1`) a aidé. Sur des codes latents, la bonne répartition peut être différente. **Il faut balayer : uniforme, logit-normal, tardif.**
- **(−)** REPA demande un encodeur 3D pré-entraîné de qualité, qu'on n'a pas. L'encodeur de l'auto-encodeur par os pourrait servir de cible d'alignement, mais c'est une spéculation. **Priorité basse.**

## Ce que j'en conclus (avis du rédacteur)

Classé par rapport entre l'effet attendu et le coût :

| Priorité | Piste | Pourquoi | Coût |
|---|---|---|---|
| 1 | **Séparer extraction et modèle dans l'éval de l'essai 2** (marching cubes contre dual contouring sur le plafond exact) | Dit si les coins arrondis viennent du champ ou du maillage | Faible, sans entraînement |
| 2 | **Codes d'os informés par les voisins** (COAP) | La réponse publiée aux coutures, anti-but n°1 de la conception | Faible, dans l'auto-encodeur |
| 3 | **Générateur = transformeur sur un jeton par os** (SALAD/PartCrafter, base `CreatureDiT`) | L'étape suivante naturelle, objet généré minuscule | Moyen |
| 4 | **Vérifier la régularité de l'espace des codes** avant le générateur | Conditionne le mélange et la qualité du flow latent | Faible |
| 5 | **Mesurer le décodeur sur grille dans le navigateur** (k os proches, affinage près de la surface) | Le vrai goulot pour tenir 1-2 s | Moyen |
| 6 | Balayage du tirage des temps en latent | Réglage gratuit | Faible |
| — | MeanFlow / shortcut, REPA, SparseFlex, SharpNet | Utiles seulement si un goulot précis apparaît | Élevé ou hors sujet aujourd'hui |

Le point le plus important à retenir, que je n'avais pas vu avant cette recherche : **le couplage OT par forme, clé du succès sur les nuages, ne se transpose pas tel quel aux codes d'os**, parce qu'ils n'ont pas de permutation à apparier. Il faut s'attendre à reposer la question du couplage (indépendant ou OT par minibatch) au moment du générateur, et la mesurer.

## Sources

- SALAD : https://arxiv.org/pdf/2303.12236
- PartCrafter : https://arxiv.org/abs/2506.05573v1 ; NeurIPS : https://neurips.cc/virtual/2025/poster/120299
- CoPart : https://arxiv.org/abs/2507.08772
- UniPart : https://arxiv.org/abs/2512.09435?context=cs
- SPLICE : https://arxiv.org/html/2512.04514v1
- Part-aware latent diffusion of neural voxel fields : https://arxiv.org/pdf/2405.00998
- GEM3D : https://arxiv.org/abs/2402.16994v2 ; https://lodurality.github.io/GEM3D/
- AniGen : https://arxiv.org/abs/2604.08746 ; https://github.com/VAST-AI-Research/AniGen
- Hunyuan3D-Omni : https://www.emergentmind.com/papers/2509.21245 ; https://huggingface.co/7ser1324/Hunyuan3D-Omni
- PartSDF : https://arxiv.org/html/2502.12985v3
- COAP : https://openaccess.thecvf.com/content/CVPR2022/html/Mihajlovic_COAP_Compositional_Articulated_Occupancy_of_People_CVPR_2022_paper.html
- Implicit blending revisited : https://researchportal.bath.ac.uk/en/publications/implicit-blending-revisited/
- SDF locaux mélangés : https://arxiv.org/pdf/2501.08577
- FlexiCubes : https://arxiv.org/abs/2308.05371v1
- SparseFlex : https://arxiv.org/abs/2503.21732
- SharpNet : https://www.arxiv.org/pdf/2601.19683
- Marching cubes WebGPU : https://app.cinevva.com/blog/2026-02-25-open-world-browser-part-07-marching-cubes ; https://github.com/Twinklebear/webgpu-experiments
- ONNX Runtime Web WebGPU : https://opensource.microsoft.com/blog/2024/02/29/onnx-runtime-web-unleashes-generative-ai-in-the-browser-using-webgpu/ ; https://www.sitepoint.com/webgpu-vs-webasm-transformers-js/
- MeanFlow : https://arxiv.org/abs/2505.13447v1
- Shortcut models : https://arxiv.org/pdf/2410.12557
- SP-GAN : https://arxiv.org/pdf/2108.04476 ; PartNeRF : https://github.com/ktertikas/part_nerf
- Reduce, Reuse, Recycle : https://arxiv.org/abs/2302.11552
- SD3 (logit-normal) : https://arxiv.org/pdf/2403.03206
- REPA : https://iclr.cc/virtual/2025/oral/31896 ; sREPA : https://arxiv.org/abs/2605.16949
