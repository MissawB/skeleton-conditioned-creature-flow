# État de l'art : représentations pour des espaces nets et des arêtes vives

Date : 2026-10-30.

**Question.** Le modèle `appendage_v1` produit une surface « épaisse » : environ 65 % des points générés sont à plus de 0.02 de la vraie surface. Les antennes de l'insecte, les jambes du robot et les coins de son cube sont plus fins que ce flou, si bien qu'ils fusionnent ou s'arrondissent.

Quatre pistes ont déjà échoué contre ce flou :
- plus de pas d'intégration ;
- un nettoyeur appris après coup ;
- des jetons de forme ;
- l'allègement de la densité des appendices (test jetable du 2026-10-30).

Il n'est donc plus obligatoire de rester sur des nuages de points, et l'aspect du rendu final est libre.

**Contraintes à tenir :**
- Le squelette guide la forme, et les chimères se font par fusion de squelettes.
- Les espaces restent nets et les arêtes vives.
- L'entraînement tient sur une RTX 4060 (8 Go) et le quota Kaggle gratuit.
- La génération tourne dans le navigateur. Aujourd'hui, elle prend 9 s pour 2048 points sur le GPU intégré.

## 1. Champs implicites globaux dans un espace latent (3DShape2VecSet, Dora)

**Le principe.** Un auto-encodeur résume chaque forme en un ensemble de vecteurs latents, et un décodeur à attention croisée répond, pour tout point de l'espace, « dedans ou dehors ». Le modèle génératif travaille ensuite dans cet espace latent. Le maillage s'obtient par marching cubes sur une grille. C'est la base de la plupart des générateurs 3D natifs ([Dora, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Dora_Sampling_and_Benchmarking_for_3D_Shape_Variational_Auto-Encoders_CVPR_2025_paper.pdf)).

**Les arêtes vives.** Dora tire ses points d'entrée en priorité sur les arêtes saillantes (Sharp Edge Sampling) et lit ce nuage avec un encodeur à double attention croisée. Il égale un auto-encodeur dense avec un espace latent 8 fois plus petit : 1 280 codes ([arXiv 2412.17808](https://arxiv.org/pdf/2412.17808)).

**Le coût.** 3DShape2VecSet entraîne son auto-encodeur sur 8 A100 et sa diffusion sur 4 A100 ([arXiv 2301.11445](https://arxiv.org/pdf/2301.11445)). Les réimplémentations allégées utilisent encore 2 à 4 GPU ([COD-VAE small](https://huggingface.co/TimSchneider42/cod-vae-16x8-small)). Sur une seule 4060, il faudrait réduire fortement la taille du modèle et le nombre d'époques (mon estimation).

**Pour nous :**
- **(+)** Les surfaces sont nettes par construction, puisque la frontière du champ est une vraie surface.
- **(−)** Le code est global : on retrouverait le problème d'`axl_v4`, où le code de forme écrase le squelette (sensibilité 0.19).
- **(−)** Le mélange de deux codes globaux ne garantit pas des parties entières.
- **(−)** Dans le navigateur, il faut interroger le décodeur sur une grille : 262 000 requêtes à 64³, 2 millions à 128³.

## 2. Voxels clairsemés à latents locaux (TRELLIS)

**Le principe.** Deux étapes de flow matching ([arXiv 2412.01506](https://arxiv.org/pdf/2412.01506)) :
- la première prédit quels voxels touchent la surface ;
- la seconde génère un latent local sur chacun de ces voxels.

Le latent local se décode en maillage ou en d'autres formats. ArtiLatent applique ce schéma aux objets articulés, en ajoutant les paramètres des articulations ([arXiv 2510.21432](https://arxiv.org/pdf/2510.21432)).

**Pour nous :**
- **(+)** Les latents sont locaux, et les détails sont fins.
- **(−)** L'échelle est hors de portée : jusqu'à 2 milliards de paramètres sur 500 000 objets, et 4 milliards pour TRELLIS.2.
- **(−)** Aucune version légère n'est documentée.
- **(−)** ArtiLatent vise des objets manufacturés, pas des créatures.

## 3. Champs implicites locaux attachés aux os (NASA, PartSDF, échantillonnage près du squelette)

**Le principe.** La forme est l'union de petits champs d'occupation, chacun exprimé dans le repère local d'un os. NASA montre que, dans ce repère, la géométrie d'une partie change peu, et que tester l'occupation évite les problèmes d'étanchéité des maillages ([NASA, ECCV 2020](https://arxiv.org/pdf/1912.03207)). PartSDF garde des parties indépendantes, chacune avec son propre code, tout en préservant la cohérence de l'ensemble. Il s'entraîne directement à partir d'annotations de parties sur la surface, sans maillage étanche ([arXiv 2502.12985](https://arxiv.org/abs/2502.12985)). Côté inférence, un travail récent sur des formes médicales ne calcule le champ que dans les voxels proches du squelette, soit environ 10 % de la grille ([arXiv 2603.07504](https://arxiv.org/pdf/2603.07504)).

**Pour nous :**
- **(+)** La structure suit le squelette. Chaque os, y compris les os d'appendice, porte son propre code de forme. Deux antennes sur deux os restent deux champs séparés, et leur union ne remplit pas l'espace entre elles.
- **(+)** Les chimères se font naturellement : les os du squelette fusionné apportent leurs codes, ce qui donne des parties entières plutôt que des débris (règle de l'utilisateur).
- **(+)** Dans le navigateur, on n'évalue le champ que près des os, avec de petits décodeurs locaux. Le maillage s'extrait par marching cubes en WebGPU, sans relecture côté processeur ([exemple de marching cubes WebGPU](https://app.cinevva.com/blog/2026-02-25-open-world-browser-part-07-marching-cubes)).
- **(−)** La supervision demande l'occupation ou la distance à la surface. Notre cache ne garde que 8192 points de surface : il faudra repartir des maillages d'Articulation-XL et gérer ceux qui ne sont pas étanches (nombre d'enroulement ou distance non signée).
- **(−)** Les jonctions entre os ont besoin d'un raccord doux, pour que l'union ne laisse pas de couture visible.
- **(−)** Une grosse partie sans os interne (la tête du robot) dépend de la qualité des os d'appendice ; un enchevêtrement d'os y serait nuisible.

**Partie générative.** Un transformeur de flow matching sur les jetons d'os (comme `CreatureDiT`) générerait le code de chaque os, conditionné par le squelette. C'est une suite directe de l'architecture actuelle.

## 4. Garder les points et ajouter un affineur local (PUDM, PUFM)

**Le principe.** Un second modèle part du nuage grossier et le densifie ou le corrige ([PUDM, CVPR 2024](https://arxiv.org/pdf/2312.02719)). PUFM++ ajoute une étape d'affinage dédiée ([arXiv 2512.20988](https://arxiv.org/html/2512.20988v1)).

**Pour nous :**
- **(+)** C'est le chantier le moins lourd, et la visionneuse reste telle quelle.
- **(−)** PUDM indique lui-même qu'il marche mal sur des entrées aux détails flous, ce qui est exactement notre cas.
- **(−)** Le nettoyeur appris a déjà montré que notre flou est une couche cohérente, pas du bruit.

## 5. Génération de créatures guidée par un squelette, aujourd'hui

- SKDream génère, à partir d'un squelette quelconque, des images multivues puis un maillage reconstruit ([CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_SKDream_Controllable_Multi-view_and_3D_Generation_with_Arbitrary_Skeletons_CVPR_2025_paper.pdf)).
- Stroke3D génère le squelette à partir de traits et de texte, en s'entraînant sur Articulation-XL 2.0, puis affine SKDream ([arXiv 2602.09713](https://arxiv.org/pdf/2602.09713)).
- Les deux passent par des modèles d'images lourds : rien n'y tient dans un navigateur.

Je n'ai trouvé aucun travail qui génère des créatures sous forme de champs implicites guidés par un squelette arbitraire. La piste 3 serait donc une combinaison originale de briques connues.

## Recommandation

**La piste 3 : des champs implicites locaux attachés aux os.** C'est la seule qui répond à la fois à ces quatre exigences :
- des espaces nets : deux os donnent deux champs ;
- des arêtes vives : la frontière du champ est une vraie surface ;
- des chimères par fusion de squelettes, avec des parties entières ;
- une génération légère dans le navigateur.

Elle prolonge directement le travail fait : squelettes, os d'appendice, transformeur sur les jetons d'os.

**Ce qu'elle demande d'abord : préparer les données.**
- reprendre les maillages ;
- calculer l'occupation près de la surface ;
- tirer des points sur les arêtes, comme Dora.

**Premier test à faire tôt :** un auto-encodeur par os, sans partie générative. Il doit montrer que l'insecte garde deux antennes et que le cube reste anguleux.
