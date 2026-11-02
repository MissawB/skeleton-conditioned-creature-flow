# État de l'art : les chimères, et où en est le projet

Date : 2026-11-02. Branche au moment de l'analyse : `feat/bone-fields` (essai 5 des champs par os configuré, pas lancé).

**Question.** Où en est la machine à chimères, et que dit la littérature, à jour de novembre 2026, sur chaque brique de l'étape 3 ? Il s'agit de la correspondance des squelettes, de la chair de l'enfant, du mélange des traits, du mode aléatoire et de l'évaluation.

**Ce que ce document ne refait pas :**
- les données, l'augmentation, le couplage OT, l'encodage des squelettes et le navigateur ([`docs/etat-de-l-art.md`](../docs/etat-de-l-art.md), parties 1 à 4 et 6) ;
- les représentations nettes ([`État de l'art représentations nettes.md`](État%20de%20l'art%20représentations%20nettes.md)) ;
- les appendices ([`État de l'art appendices externes.md`](État%20de%20l'art%20appendices%20externes.md)) ;
- les pistes après les champs par os ([`État de l'art pistes d'amélioration.md`](État%20de%20l'art%20pistes%20d'amélioration.md)).

Les travaux déjà cités dans `docs/etat-de-l-art.md` §5 (AnyTop, UniMate, Motion2Motion, Gromov-Wasserstein, slerp, Composable Diffusion, MagicMix, AID, ATIH, Olearo et al., DreamCreature, Chimera, CoPart, Picbreeder) ne sont repris que lorsqu'un fait nouveau change leur lecture.

## En bref

1. **L'étape 3 n'a pas commencé.** Tout ce qui la prépare existe déjà dans le modèle : la présence par articulation, le code z, les rigs étendus et l'export ONNX. Seule manque la **fusion des squelettes**, qui ne dépend pas de la représentation (nuage ou champs).
2. **Les planches de mélange disent toutes la même chose.** Mélanger les codes sur le squelette d'un seul parent ne mélange rien : la créature bascule d'un parent à l'autre vers 50 %. Le levier, c'est le squelette.
3. **L'état de l'art d'octobre doit être corrigé.** Il affirmait qu'« aucun article ne mélange deux squelettes de topologies différentes ». **CharacterMixer** (Computer Graphics Forum, 2024) le fait : correspondance hiérarchique des os, squelette unifié, puis interpolation des SDF os par os. **Muses** (2026) compose des créatures fantastiques guidé par un squelette. La nouveauté du projet se resserre, mais elle reste réelle (§8).
4. **CharacterMixer valide la direction des champs par os.** Un champ par os, plus une correspondance d'os, donne directement une règle de chimère. C'est un argument fort pour continuer les champs, et un mode d'emploi pour l'étape 3.
5. **Ma recommandation principale** est de lancer un prototype d'étape 3 **maintenant, sur `appendage_v1`**, sans attendre la fin des champs : la fusion des squelettes et la mesure « pourcentage affiché → part perçue » servent quelle que soit la représentation retenue.

---

## 1. Où en est le projet

### 1.1 Le chemin parcouru

| Date | Étape | Résultat clé |
|---|---|---|
| jusqu'au 25/10 | Quadrupèdes procéduraux (35 articulations, 5 familles) | Famille reconnue 40/40, écart médian à la surface 0.0029 grâce au couplage OT par forme ; publié sur HF |
| 26/10 | Étape 1 : données Articulation-XL2.0 | 40 218 créatures d'entraînement, 8192 points avec poids de peau, 6 % d'échecs d'orientation |
| 27/10 | Étape 2a : `CreatureDiT` à squelette libre + code z | `axl_v4` : COV 91 %, mais le z domine (sensibilité au squelette 0.68 → 0.19), surfaces floues, têtes illisibles |
| 27/10 | Étape 2b : passe visage | NO-GO qualité, infrastructure gardée |
| 27/10 | Nettoyeur de surface | Arrêt tôt : le voile du générateur est cohérent, pas du bruit |
| 28-30/10 | Jetons de forme, puis os d'appendice | `appendage_v1` (Kaggle, 58 ép.) : perdus loin 52 % → 26 %, voile 35 % → 22 %, sensibilité 0.49 ; « perdus en tout » 29 % (but < 18 %) manqué |
| 30/10-02/11 | Champs d'occupation par os (auto-encodeur) | 4 essais, aucun but atteint ; le plafond (occupation exacte) passe tous les buts, donc c'est l'apprentissage qui bloque, pas la représentation |

Le meilleur modèle génératif reste `appendage_v1` (`checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt`).

### 1.2 Ce qui est déjà prêt pour les chimères

- **Présence par articulation.** `CreatureDiT` reçoit une valeur `presence` par articulation. Une articulation à 0 est masquée comme du padding, et une articulation qui s'efface reçoit un biais `log(presence)` sur ses clés dans la cross-attention points → articulations (`models/creature_dit.py:60-66`). L'augmentation entraîne ce mécanisme : un sous-arbre tiré au hasard rétrécit vers son point d'attache, ou disparaît (`data/axl/augment.py`, `subtree_prob`). C'est exactement la charnière que l'état de l'art d'octobre jugeait indispensable. **Elle n'a jamais été évaluée seule** : aucune mesure ne dit encore si une aile à 0.3 de présence donne une petite aile propre ou des débris.
- **Code de forme z** (64 nombres, déterministe, abandon aléatoire à l'entraînement), encodé depuis le vrai nuage de chaque créature du catalogue.
- **Rigs étendus.** Les os d'appendice sont précalculés pour toute la bibliothèque (annexe `<split>_appendages.npz`). L'utilisateur ne dessine jamais d'os.
- **Export ONNX** du réseau de vitesse (43,7 Mo, écart à PyTorch de 6·10⁻⁶), boucle d'Euler en JS.
- **Planches de mélange** (`scripts/parts_plates.py`) : elles mélangent linéairement deux codes à 90/50/10 % sur le squelette du parent dominant.

### 1.3 Ce qui manque

- **La fusion des squelettes : rien n'est écrit.** Le seul code de chimère du dépôt, `pipeline/hybrid_splicer.py`, date des quadrupèdes. Il greffe le sous-arbre d'un donneur sur un hôte à topologie fixe (35 articulations nommées). C'est la greffe « patchwork » que la conception condamne, et elle ne s'applique pas aux squelettes libres.
- **Une mesure de chimère.** Le classifieur de familles n'existe que pour les quadrupèdes. Aucun critère chiffré ne vérifie encore l'anti-objectif « 90/10 qui donne 50/50 ».
- **La visionneuse** ne sait que passer d'une créature précalculée à une autre (`morph` dans `viewer/app.js`). Elle n'a ni curseurs de parents ni génération en direct.
- **La vitesse dans le navigateur** : 9 s par créature à 2048 points sur le GPU intégré AMD, pour un budget de 1 à 2 s.

### 1.4 Diagnostic

Trois mesures du projet pèsent directement sur l'étape 3 :

1. **Le squelette fixe la silhouette.** Avec les os d'appendice, la sensibilité au squelette est remontée à 0.49-0.57. Les planches de mélange montrent donc une bascule : à 10 % de B, la créature est presque B dès que son squelette est celui de B. C'est le comportement voulu par la conception (le squelette guide), et cela veut dire que **la qualité des chimères dépendra d'abord de la fusion des squelettes**, bien plus que du mélange des codes.
2. **Les os d'appendice sont vitaux.** Sans eux, `appendage_v1` perd 62 % des parties loin du corps (contre 26 %). La fusion ne doit jamais en perdre un en route.
3. **La surface reste le goulot de qualité.** Voile, têtes et coins arrondis touchent les parents comme les enfants. Depuis une semaine, toutes les branches portent sur ce point.

D'où le constat principal : **la chimère attend derrière la qualité de surface alors que sa pièce manquante n'en dépend pas.** La correspondance et la fusion des squelettes produisent un squelette, des présences et un z. Elles alimentent `appendage_v1` aujourd'hui, et elles alimenteront demain un générateur de codes d'os sans changement.

---

## 2. Correction : deux travaux mélangent déjà des squelettes de topologies différentes

### CharacterMixer (Zhan, Fu, Ritchie ; Computer Graphics Forum 43(2), Eurographics 2024)

- **Ce qu'il fait.** Il interpole deux personnages riggés dont les maillages et les squelettes ont des topologies différentes, et le personnage intermédiaire reste animable ([arXiv 2402.15580](https://arxiv.org/abs/2402.15580) ; [Eurographics DL](https://diglib.eg.org/handle/10.1111/cgf15047)).
- **Correspondance.** Il calcule une **correspondance hiérarchique** entre les deux squelettes, d'où un **squelette unifié** dont la pose pilote les deux extrémités. Les os appariés tombent dans trois classes : **1 à 1** (« Constrained »), **1 à plusieurs** (« Loose », par exemple une queue) et **1 à rien** (« Virtual », par exemple des canons sur l'épaule).
- **Géométrie.** Chaque os porte son propre **SDF**, et le personnage est l'union de ces champs. L'interpolation est une **interpolation linéaire des SDF des os appariés**.
- **Évaluation.** Il est comparé à l'interpolation par transport optimal de Solomon et al. et à une méthode de correspondance apprise sur maillages ; il est jugé meilleur visuellement, sans métrique de mélange standard.
- **Détails non vérifiés.** D'après une recension tierce, la correspondance adapte une méthode 2D de correspondance de mises en page (Xu et al.), et les SDF sont calculés sur une grille 128³ ([Moonlight](https://www.themoonlight.io/fr/review/charactermixer-rig-aware-interpolation-of-3d-characters)). Je n'ai pas pu vérifier ces deux points dans l'article : le PDF dépasse la taille lisible par mes outils.

### Muses (arXiv 2601.03256, janvier 2026, révisé en juin)

Muses crée des créatures fantastiques sans entraînement, à partir d'une description textuelle ([arXiv 2601.03256](https://arxiv.org/abs/2601.03256) ; [HTML v2](https://arxiv.org/html/2601.03256v2)).
- **Sources.** Les créatures sources sont générées par TRELLIS. Leurs squelettes et poids de peau viennent de Puppeteer.
- **Découpage en parties.** Une heuristique classe les branches du squelette après nettoyage du graphe : racine près du bassin, feuilles basses pour les pattes, chemin postérieur centré pour la queue, nœud de fort degré pour la jonction du tronc, branches symétriques pour les ailes ou les pattes, branche restante pour la tête.
- **Assemblage.** Un LLM (Qwen-Plus) reçoit la catégorie, la position, la taille et l'orientation de chaque partie. Il en déduit les connexions et exprime la disposition en rotations, translations et échelles ; « deux têtes » donne des copies symétriques.
- **Composition.** Elle se fait dans l'espace latent structuré de TRELLIS. Les poids de peau sont agrégés en poids de région, puis transférés aux voxels. La composition se fait **dans l'espace grossier 16³, pas dans l'espace 64³** : l'ablation montre qu'assembler directement en 64³ laisse des coutures, des trous et des décalages. Les chevauchements sont moyennés par poids.
- **Évaluation.** CLIPScore et VQAScore (30 échantillons), étude utilisateur (10 exemples, 60 votants), taux d'échec selon la complexité du squelette (environ 10 %).
- **Limites déclarées.** Une erreur de TRELLIS ou de Puppeteer bloque la chaîne, et seules les catégories squelettisables sont couvertes.

### Ce que cela change

**Établi.**
- Mélanger deux squelettes de topologies différentes est publié (CharacterMixer), et composer des parties de créatures guidé par le squelette aussi (Muses).
- Les deux confirment la leçon d'octobre : la cohérence vient d'un **support partagé** (squelette unifié, espace latent grossier commun), pas de la juxtaposition.
- Les trois classes d'os de CharacterMixer recouvrent exactement les cas de l'étape 3. Les os **1 à rien** correspondent à la présence qui s'efface, déjà prévue dans le modèle.

**Déduit.**
- La phrase « aucun article ne mélange deux squelettes de topologies différentes » est à retirer de `docs/etat-de-l-art.md` §5 et de `docs/conception.md` (étape 3, « contribution originale »).
- Le positionnement révisé est détaillé au §8.

---

## 3. Mettre deux squelettes en correspondance

### Ce qui existe

- **Correspondance hiérarchique, os par os** (CharacterMixer, §2). Elle produit des appariements 1-1, 1-n et 1-0, puis un squelette unifié.
- **Classification heuristique des branches** (Muses, §2). Les branches reçoivent un rôle (tronc, tête, queue, pattes, ailes) par la géométrie et la symétrie, sans noms d'articulations. Muses ne fait pas d'interpolation : il choisit des parties et les place.
- **Correspondance clairsemée** (Motion2Motion). L'incohérence topologique interdit un appariement os à os complet ; quelques appariements d'os suffisent pour transférer du mouvement ([arXiv 2508.13139](https://arxiv.org/html/2508.13139)).
- **Similarité de chemins entre extrémités** (Bai et Latecki, PAMI 2008). Deux graphes de squelettes de structures différentes s'apparient en comparant les chemins géodésiques entre leurs extrémités ; c'est robuste aux branches parasites ([PDF](https://cis.temple.edu/~latecki/Papers/PAMIshape08.pdf)).
- **Gromov-Wasserstein partiel et fusionné.** La formulation FPGW (2025) compare des objets structurés de masses totales différentes, admet une (semi-)métrique et résiste mieux aux nœuds aberrants grâce à l'appariement partiel ([arXiv 2502.09934](https://arxiv.org/abs/2502.09934)). Une relaxation semi-définie de GW, testée sur des animaux 3D, donne des distances plus faibles entre deux éléphants qu'entre un éléphant et un chat ([arXiv 2312.14572](https://arxiv.org/pdf/2312.14572)). Aucun travail trouvé n'applique FGW à des squelettes d'animaux.
- **Espaces latents de squelettes**, qui remplaceraient la correspondance par une interpolation dans un espace appris :
  - **Stroke3D** (ICLR 2026) : un VAE de graphe de squelette (Sk-VAE) et un DiT génèrent des squelettes à partir de traits 2D et de texte ([arXiv 2602.09713](https://arxiv.org/abs/2602.09713)) ;
  - **TopoCap** (SIGGRAPH 2026) : un CVAE de graphe comprime des chaînes cinématiques hétérogènes en un code de taille fixe ([arXiv 2606.12153](https://arxiv.org/abs/2606.12153)) ;
  - **AniGen** : le squelette devient un champ vectoriel dense, donc un latent de taille fixe pour des rigs de complexité quelconque ([arXiv 2604.08746](https://arxiv.org/html/2604.08746v2)).

  Aucun des trois ne publie d'interpolation entre squelettes.

### Pour nous

- **(+) CharacterMixer donne le patron à reprendre.** Il faut des chaînes appariées, puis des os appariés dans les chaînes, en trois classes. C'est l'ordre « chaînes d'abord » déjà décidé dans la conception, et les os « virtuels » sont la présence.
- **(+) L'heuristique de Muses remplace les noms d'articulations qui nous manquent.** Articulation-XL n'a pas de noms lisibles fiables. Les rôles de chaîne (tronc, tête, queue, membre, aile, appendice) se tirent de la géométrie : position relative à la racine, hauteur, symétrie gauche/droite, longueur. Notre étape 1 sait déjà trouver la tête (`head_joint`) et le côté gauche/droit (89 % des orientations). Les os d'appendice ont un rôle connu par construction, puisqu'ils viennent de l'annexe.
- **(+) Un solveur partiel règle le cas 1-0.** On peut utiliser un Hongrois avec une colonne « non apparié » au coût fixe, ou FGW partiel (POT, pur Python). À 100-150 os, les deux prennent quelques millisecondes et tournent aussi en JS pour la visionneuse.
- **(−) Les latents de squelettes sont séduisants mais risqués.** Interpoler dans un VAE de graphe peut faire naître des topologies intermédiaires arbitraires (une patte qui apparaît à 37 %), ce qui va contre la continuité exigée. Il faudrait aussi entraîner un modèle de plus. Une correspondance explicite reste contrôlable et lisible.
- **(?) Le cas 1-n (« Loose ») est le plus délicat.** Exemples : une queue de 3 os contre une de 12, ou deux paires de pattes contre une. Le rééchantillonnage par longueur d'arc (déjà prévu) le règle pour les chaînes. Pour les membres en surnombre (insecte contre quadrupède), la règle la plus simple est 1-0 : les pattes en trop s'effacent avec le poids de leur parent.

---

## 4. Faire pousser la chair de l'enfant

### Ce qui existe

- **Interpolation de champs par os** (CharacterMixer). Une interpolation linéaire des SDF des os appariés, union des champs, sur le squelette unifié. Elle est simple, sans apprentissage, et elle tient la topologie.
- **Interpolation de latents de parties.** PartSDF interpole linéairement les latents de parties et les rotations par slerp ([arXiv 2502.12985](https://arxiv.org/pdf/2502.12985)) ; CoPart débruite des latents de parties ensemble ([ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Dong_From_One_to_More_Contextual_Part_Latents_for_3D_Generation_ICCV_2025_paper.pdf)) ; OmniPart prédit d'abord des boîtes de parties, puis leurs latents structurés ([arXiv 2507.06165](https://arxiv.org/pdf/2507.06165)).
- **Composition dans un espace grossier commun** (Muses, §2). Assembler en 16³ puis laisser le générateur raffiner fait disparaître les coutures que l'assemblage fin laisse.
- **Mélange dans l'attention** (MorphAny3D, CVPR 2026). Il morphe entre deux formes sans entraînement, en mélangeant les traits latents de la source et de la cible **dans les cross-attentions** du générateur (« Morphing Cross-Attention »), avec une self-attention qui reprend les traits de l'image précédente pour la continuité temporelle et une correction d'orientation ; le morphing inter-catégories est revendiqué ([arXiv 2601.00204](https://arxiv.org/abs/2601.00204)). Les couches touchées et le calendrier ne figurent pas dans le résumé.
- **Morphing géométrique.** Les barycentres de Wasserstein donnent des transitions géométriques sans sémantique ([Solomon et al.](https://graphics.pixar.com/library/OptimalTransportation/paper.pdf)). ARC-Flow interpole des formes articulées en gardant un squelette localement rigide ([arXiv 2503.02606](https://arxiv.org/abs/2503.02606)). FLOWING (2025) morphe des représentations implicites par flots neuronaux, mais reconnaît ses limites face aux changements de topologie ([arXiv 2510.09537](https://www.emergentmind.com/papers/2510.09537)). La correspondance adaptative à la topologie (2025) optimise un gabarit à la bonne topologie ([arXiv 2509.06862](https://arxiv.org/abs/2509.06862)).

### Pour nous

Deux voies, selon la représentation retenue :

**Voie nuage (`appendage_v1`, disponible aujourd'hui).**
- Le squelette fusionné, avec ses présences, est donné tel quel à `CreatureDiT`. Le modèle fait pousser une chair continue, puisqu'il n'a appris que des créatures cohérentes.
- C'est l'équivalent, pour notre modèle, de la composition grossière de Muses : le support partagé est le squelette, et le générateur fait le raccord.
- **Risque n° 1 : la présence intermédiaire.** Une aile à 30 % de présence a-t-elle été vue à l'entraînement ? Oui pour les sous-arbres qui rétrécissent vers leur point d'attache (augmentation `subtree_prob`). Mais personne n'a regardé le résultat. **C'est la première mesure à faire** (§9).

**Voie champs par os (si l'auto-encodeur atteint ses buts).**
- C'est la recette de CharacterMixer, avec des champs appris à la place des SDF exacts : codes d'os appariés interpolés, os 1-0 au code abaissé par la présence, union douce déjà dans `BoneFieldAE`.
- **(+)** Elle garantit des parties entières : un os présent donne un champ, un os absent n'en donne pas. La règle « à 10 % il n'en reste rien » devient exacte.
- **(−)** C'est un patchwork par construction. L'union de champs d'os mélangés n'a aucune raison de fondre les traits : une tête de lion sur un cou de dragon garde sa jointure. CharacterMixer interpole **deux** personnages pour une animation, pas pour créer un être nouveau. Pour fondre, il faut un générateur de codes conditionné par le squelette fusionné (rapport « pistes », §1), qui régénère des codes cohérents au lieu de les interpoler à la main.
- **(?)** Le rapport « pistes » notait déjà qu'interpoler des codes d'os suppose un espace lisse. L'auto-encodeur actuel n'a ni KL ni bruit sur les codes ; c'est à vérifier avant d'y compter.

**Mélange dans l'attention, transposé (déduction).**
- Notre cross-attention points → articulations accepte déjà des clés pondérées par `log(presence)`. On peut y donner **les deux squelettes alignés à la fois** : les articulations de A avec la présence w_A et celles de B avec w_B. C'est l'analogue de la Morphing Cross-Attention de MorphAny3D.
- **(−)** Le risque est de faire pousser deux corps superposés, les « fantômes » qu'octobre craignait. Une variante plus sûre mélange les **mémoires de l'encodeur** des articulations appariées (sortie de `skeleton_encoder`) plutôt que leurs positions d'entrée.
- C'est une expérience à une heure de code, sans entraînement, à n'essayer qu'après la fusion simple.

---

## 5. Mélanger les traits : codes, vitesses et calendriers

### Ce qui existe

- **Sommer des vitesses = produit d'experts.** CompFlow (ICML 2026) montre que la somme de vitesses conditionnelles réalise une composition en produit d'experts, ce qui étend le CFG à un nombre quelconque de conditions, sans réentraînement ni échantillonneur spécial ([ICML 2026](https://icml.cc/virtual/2026/69353)). DCFM (2026) montre que des modèles de flow entraînés **séparément** ont des champs de vitesse incompatibles, et propose un objectif qui impose un champ partagé ([arXiv 2606.10153](https://arxiv.org/abs/2606.10153)).
- **Chemins non linéaires entre concepts éloignés.** Vibe Spaces (CVPR 2026) part du constat que l'interpolation linéaire entre deux concepts éloignés donne des intermédiaires incohérents. Il apprend une variété en graphe hiérarchique et suit ses **géodésiques** de faible dimension ; les humains jugent ses mélanges plus créatifs et plus cohérents ([arXiv 2512.14884](https://arxiv.org/abs/2512.14884)).
- **Calendriers** (déjà cités en octobre) : MagicMix fixe la disposition dans les premiers pas, puis bascule ; AID suit une loi bêta dans l'attention.
- **Croisement par le bruit.** Diffusion Crossover (avril 2026) traite le croisement de deux individus comme une interpolation de leurs séquences de bruit, en images ([arXiv 2604.14790](https://arxiv.org/html/2604.14790v1)).

### Pour nous

- **(+) Le multi-z sur un même squelette est maintenant justifié.** CompFlow fonde la somme de vitesses comme produit d'experts, à condition que les experts viennent **du même modèle**. Cela valide la règle d'octobre : composer des vitesses seulement sur **le même** squelette fusionné, en ne faisant varier que z (v = Σ w_i v(x, t | S_fusion, z_i)). DCFM confirme qu'il ne faut pas composer des vitesses conditionnées par des squelettes différents.
- **(+) Le chemin des codes peut passer par le catalogue.** La transposition directe de Vibe Spaces est simple. On construit un graphe kNN des 40 000 codes z du catalogue, on cherche le plus court chemin de z_A à z_B, et on suit ce chemin au lieu de la droite. L'enfant passe ainsi par des codes de créatures réelles. Ça ne coûte rien à essayer, mais ça ne vaut que si le mélange des codes compte. Or, sur les planches actuelles, il compte peu (§1.4).
- **(+) Le bruit doit être partagé.** C'est cohérent avec Diffusion Crossover et avec la règle d'octobre (même bruit initial tout au long du curseur).
- **(?) Le calendrier à la MagicMix reste une hypothèse.** Un z dominé par le parent majoritaire en début de trajectoire, puis glissant vers le minoritaire, est faisable en une ligne, puisque z entre par AdaLN à chaque pas. Rien ne dit que cela aide sur des nuages ; c'est à mesurer.

---

## 6. Le mode aléatoire et l'exploration

### Ce qui existe

- **Évolution interactive de latents.** Deep Interactive Evolution met le latent d'un GAN sous contrôle évolutionnaire ([Bontrager et al.](https://deepai.org/publication/deep-interactive-evolution)). Merino et al. font évoluer des structures Minecraft avec un générateur 3D ([PCG Workshop 2023](https://pcgworkshop.com/archive/merino2023interactive.pdf)). Diffusion Crossover (2026) fait de même par le bruit, en images.
- **Disposition par un LLM** (Muses). Un LLM assemble des parties décrites par catégorie, taille et orientation, et gère les comptes (« deux têtes »).

### Pour nous

- **(+)** Le bouton « refaire naître » à la Picbreeder reste gratuit : squelette fusionné, présences et z forment une recette fermée par mélange, et un enfant peut devenir parent.
- **(+)** Le choix des parents compte plus que les poids (Olearo et al.). Le coût de correspondance des squelettes (§3) donne un filtre naturel : on tire des parents de familles différentes, mais sous un seuil de coût, pour éviter les paires sans aucune chaîne commune.
- **(−)** Un LLM pour la disposition (Muses) sort de nos contraintes : il faudrait un appel réseau payant ou un modèle local lourd dans la page. Il ne servirait que pour des requêtes textuelles, hors du périmètre actuel.

---

## 7. Évaluer une chimère

### Ce qui existe

- **Muses** : CLIPScore et VQAScore (VQAScore étant plus fiable pour les descriptions compositionnelles), une étude utilisateur, et un taux d'échec par complexité du squelette.
- **Vibe Spaces** : une DreamSim masquée par attribut, qui mesure la similarité du milieu du mélange à chaque entrée ; les auteurs reconnaissent qu'elle ne capte pas tout. S'y ajoutent des jugements humains, un raisonnement par LLM et un score de difficulté fondé sur la longueur géodésique ([CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Vibe_Spaces_for_Creatively_Connecting_and_Expressing_Visual_Concepts_CVPR_2026_paper.html)).
- **Olearo et al.** (100 participants) : aucune méthode ne domine, et tout dépend de la paire, de la distance conceptuelle et de la graine ([arXiv 2506.23630](https://arxiv.org/abs/2506.23630)). Leurs mélanges sont toujours 50/50.
- **Aucun travail trouvé ne mesure la part perçue en fonction du pourcentage demandé.** C'est toujours vrai en novembre 2026.

### Pour nous

Une batterie de mesures possible, de la moins chère à la plus chère :

1. **Continuité.** Distance de Chamfer entre enfants successifs le long du curseur, par pas de 5 %. Un saut isolé signale une bascule de topologie ou de squelette (la bascule à 50 % des planches actuelles).
2. **Part perçue géométrique.** On note d_A et d_B, les distances de Chamfer de l'enfant à chaque parent, ramenées au squelette commun, et on pose p_A = d_B / (d_A + d_B). La courbe p_A(w_A) doit être monotone et proche de la diagonale. C'est elle qui chiffre l'anti-objectif « 90/10 → 50/50 ».
3. **Part perçue visuelle.** On rend chaque nuage sous 4 vues et on mesure la similarité DINOv2 ou DreamSim aux rendus de chaque parent : c'est la transposition 3D de la mesure de Vibe Spaces et d'ATIH. Elle tourne sur le GPU local.
4. **Intégrité.** On garde les mesures du projet (perdus loin, voile), calculées sur le squelette fusionné, et on compte les morceaux flottants (composantes connexes) pour les champs.
5. **Jugement humain** sur une planche fixe de 10 paires : c'est le critère « réussi quand » de la conception.

La courbe de la mesure 2 est la « première publiable » annoncée en octobre, et elle le reste.

---

## 8. Positionnement révisé

| | Entrée | Squelettes de topologies différentes | Pondéré, 2-3 parents | Chair | Apprentissage | Coût d'inférence |
|---|---|---|---|---|---|---|
| CharacterMixer (2024) | 2 personnages riggés | oui, correspondance hiérarchique | 2 parents, t ∈ [0, 1] | SDF par os interpolés (pas de fusion) | aucun | CPU, grille de voxels |
| Muses (2026) | texte | assemble des parties de plusieurs sources | non (sélection de parties) | composition en latent grossier, raffinée par TRELLIS | aucun (modèles géants pré-entraînés) | GPU lourd + LLM |
| MorphAny3D (2026) | 2 formes TRELLIS | sans squelette | 2, morphing temporel | mélange dans l'attention | aucun | GPU lourd |
| DreamBeast (2024) | texte par partie | sans squelette | non | distillation SDS | optimisation par forme | minutes à heures ([arXiv 2409.08271](https://arxiv.org/pdf/2409.08271)) |
| **Projet** | catalogue de 40 000 créatures | oui (à construire) | **oui, 2-3 parents** | **générateur appris conditionné par le squelette fusionné** | court, sur GPU grand public | **navigateur** (but 1-2 s) |

**Ce qui reste original :**
- un **générateur appris** qui fait pousser la chair sur un squelette fusionné, au lieu de juxtaposer des champs (CharacterMixer) ou d'assembler des parties (Muses) ;
- des **poids continus pour 2 à 3 parents**, avec une courbe pourcentage → part perçue mesurée ;
- **tout dans le navigateur**, sur un modèle de quelques dizaines de Mo entraîné avec du calcul gratuit.

**Ce qui ne l'est plus :**
- l'idée même de mettre en correspondance deux squelettes de topologies différentes pour les mélanger. CharacterMixer devient la ligne de base à citer dans le README, comme SKDream l'est pour la génération depuis un squelette.

---

## Ce que j'en conclus (avis du rédacteur)

Classé par rapport entre l'effet attendu et le coût :

| Priorité | Piste | Pourquoi | Coût |
|---|---|---|---|
| 1 | **Mesurer la présence seule sur `appendage_v1`** : un parent, un sous-arbre (aile, queue, os d'appendice) à présence 1 → 0 par pas de 0.1 | La charnière de toute l'étape 3 n'a jamais été vue ; si elle laisse des débris, il faut le savoir avant d'écrire la fusion | Très faible, sans entraînement |
| 2 | **Fusion des squelettes v0** (`data/axl/chimera.py`) : rôles de chaîne par la géométrie (à la Muses), appariement des chaînes puis des os par Hongrois avec colonne « non apparié », classes 1-1 / 1-n / 1-0 (à la CharacterMixer), interpolation des positions, présence = poids du parent pour les os 1-0, os d'appendice toujours gardés | La pièce manquante, indépendante de la représentation ; c'est la contribution du projet | Moyen, CPU, tests unitaires faciles |
| 3 | **Mesures de chimère 1 à 3** (§7) et planche fixe de 10 paires | Chiffre l'anti-objectif « 90/10 → 50/50 » avant tout réglage | Faible |
| 4 | Multi-z sur squelette fusionné et calendrier de z à la MagicMix | Justifié par CompFlow ; une ligne de code chacun | Faible |
| 5 | Chemin des codes par graphe kNN du catalogue (à la Vibe Spaces) | Seulement si la mesure 3 montre que le code compte | Faible |
| 6 | Mélange des mémoires d'articulations dans la cross-attention (à la MorphAny3D) | Expérience sans entraînement, risque de fantômes | Faible |
| 7 | Remplacer `pipeline/hybrid_splicer.py` (greffe à topologie fixe) ou l'archiver | Obsolète et contraire à la conception | Très faible |
| — | Espace latent de squelettes (Sk-VAE, Graph CVAE) ; disposition par LLM | Moins contrôlable, coûteux, hors contraintes | Élevé |

**Sur l'articulation avec les champs par os.** Je ne recommande pas d'abandonner la branche : CharacterMixer montre que « un champ par os + une correspondance » est une recette de chimère qui marche, et le plafond des champs passe tous les buts. Mais la fusion des squelettes (pistes 1 à 3) peut avancer **en parallèle**, sur le modèle qui marche déjà. Si les champs aboutissent, la même fusion leur donnera leur squelette d'entrée. S'ils n'aboutissent pas, l'étape 3 aura quand même un prototype complet, mesuré et montrable dans la visionneuse.

**Le point que je n'avais pas vu avant cette recherche :** un champ par os interpolé (CharacterMixer) est un *morphing*, pas une *fusion*. Il interpole des parties qui gardent leurs jointures. Si la chair doit vraiment se fondre (l'anti-objectif n° 1 de la conception), il faut qu'un modèle génératif régénère la forme sur le squelette fusionné. C'est ce que fait déjà `CreatureDiT`, et ce que devra faire le futur générateur de codes d'os. Interpoler des codes à la main ne le fera pas.

## Sources

Nouvelles par rapport aux rapports précédents :
- CharacterMixer : [arXiv 2402.15580](https://arxiv.org/abs/2402.15580) ; [Eurographics Digital Library](https://diglib.eg.org/handle/10.1111/cgf15047) ; recension [Moonlight](https://www.themoonlight.io/fr/review/charactermixer-rig-aware-interpolation-of-3d-characters) (détails non vérifiés)
- Muses : [arXiv 2601.03256](https://arxiv.org/abs/2601.03256) ; [HTML v2](https://arxiv.org/html/2601.03256v2)
- MorphAny3D (CVPR 2026) : [arXiv 2601.00204](https://arxiv.org/abs/2601.00204)
- DreamBeast : [arXiv 2409.08271](https://arxiv.org/pdf/2409.08271)
- OmniPart : [arXiv 2507.06165](https://arxiv.org/pdf/2507.06165)
- ARC-Flow : [arXiv 2503.02606](https://arxiv.org/abs/2503.02606)
- Correspondance adaptative à la topologie : [arXiv 2509.06862](https://arxiv.org/abs/2509.06862)
- FLOWING : [arXiv 2510.09537](https://www.emergentmind.com/papers/2510.09537)
- Path Similarity Skeleton Graph Matching : [PAMI 2008](https://cis.temple.edu/~latecki/Papers/PAMIshape08.pdf)
- Fused Partial Gromov-Wasserstein : [arXiv 2502.09934](https://arxiv.org/abs/2502.09934)
- Relaxations SDP de Gromov-Wasserstein : [arXiv 2312.14572](https://arxiv.org/pdf/2312.14572)
- Stroke3D (ICLR 2026) : [arXiv 2602.09713](https://arxiv.org/abs/2602.09713)
- TopoCap (SIGGRAPH 2026) : [arXiv 2606.12153](https://arxiv.org/abs/2606.12153)
- AniGen : [arXiv 2604.08746](https://arxiv.org/html/2604.08746v2)
- CompFlow (ICML 2026) : [page ICML](https://icml.cc/virtual/2026/69353)
- Decentralized Compositional Flow Matching : [arXiv 2606.10153](https://arxiv.org/abs/2606.10153)
- Vibe Spaces (CVPR 2026) : [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Vibe_Spaces_for_Creatively_Connecting_and_Expressing_Visual_Concepts_CVPR_2026_paper.html) ; [arXiv 2512.14884](https://arxiv.org/abs/2512.14884)
- Diffusion Crossover : [arXiv 2604.14790](https://arxiv.org/html/2604.14790v1)
- Deep Interactive Evolution : [DeepAI](https://deepai.org/publication/deep-interactive-evolution) ; Merino et al. : [PCG Workshop 2023](https://pcgworkshop.com/archive/merino2023interactive.pdf)

Reprises : Motion2Motion [arXiv 2508.13139](https://arxiv.org/html/2508.13139) ; PartSDF [arXiv 2502.12985](https://arxiv.org/pdf/2502.12985) ; CoPart [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Dong_From_One_to_More_Contextual_Part_Latents_for_3D_Generation_ICCV_2025_paper.pdf) ; Olearo et al. [arXiv 2506.23630](https://arxiv.org/abs/2506.23630) ; Solomon et al. [Pixar](https://graphics.pixar.com/library/OptimalTransportation/paper.pdf).
