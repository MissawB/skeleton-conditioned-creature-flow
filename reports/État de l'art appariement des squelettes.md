# État de l'art : apparier deux squelettes pour qu'une chimère n'ait qu'une tête

Date : 2026-11-08. Branche : `feat/bone-fields`, juste après la planche SDEdit (`build/local_sdedit/plate.png`).

**Question.** Dans les chimères, des têtes, des pattes et d'autres membres apparaissent en double au lieu de fusionner. Le défaut vient de la fusion des squelettes (`data/axl/chimera.py`, `match_chains`) : une chaîne d'os sans partenaire dans l'autre parent est gardée telle quelle, à la taille du poids de son parent. Que fait la littérature, à jour de novembre 2026, pour apparier deux squelettes de topologies différentes ? Et que faut-il changer chez nous ?

**Ce que ce document ne refait pas.** [`État de l'art chimères.md`](État%20de%20l'art%20chimères.md) (2026-11-02) a déjà présenté CharacterMixer et Muses, et a fixé l'ordre « chaînes d'abord, puis os ». Ce document mesure pourquoi notre version échoue, et ajoute ce qui manquait : le reciblage de mouvement entre topologies différentes, l'étiquetage sémantique des articulations, et les noms d'os de nos propres données.

## En bref

1. **Notre appariement rate presque tout.** Sur les 6 couples de la planche, il ne relie que 3 à 5 chaînes par couple, essentiellement le bassin et le début de la colonne. **Aucune tête n'est appariée, et presque aucune patte** : 0 patte sur 4 possibles entre la souris et l'abeille. Augmenter le prix du « non apparié » de 0,6 à 2,5 ne fait apparier **aucune tête de plus**. Le défaut est donc structurel, pas un mauvais réglage.
2. **Notre version a gardé la forme de CharacterMixer, mais en a perdu les ingrédients décisifs.**
   - CharacterMixer compare les os aussi par leur **octant autour de la racine** et par leur **niveau dans la hiérarchie**. Ces deux termes lui permettent d'apparier un bras d'humain avec une patte avant de quadrupède.
   - Il calcule aussi un **coût de branche récursif, avec la direction vers la racine**. Sans ce terme, sa précision tombe de 86 % à 17 %.
   - Son prix du « rien » est **proportionnel à la longueur de la branche**. Le nôtre est fixe et bas.
   - Il ne coupe jamais la descente comme le fait notre règle « sous-arbres de tailles trop différentes ». Chez nous, cette règle condamne tout ce qui pend sous une chaîne sans partenaire, à commencer par la tête.
3. **Les travaux récents qui réussissent entre espèces raisonnent par régions du corps.**
   - Muses étiquette les branches par règles géométriques : tronc, tête, queue, pattes, ailes.
   - PALUM (2026) regroupe les articulations en six régions et les met en correspondance région par région.
   - Rigel3D (2026) donne à chaque articulation une étiquette en langage libre pour le reciblage.
   - Le reciblage entre humain et quadrupède passe par des parties fonctionnelles, pas par des correspondances articulation à articulation.
4. **Correction du rapport du 2026-11-02 : nos données ont des noms d'os lisibles.** Ce rapport affirmait qu'Articulation-XL n'en avait pas de fiables. Mesuré sur les 1 736 créatures du test :
   - un os nommé comme une tête chez **90 % des humanoïdes et 67 % des animaux** ;
   - des os de jambe nommés chez 95 % et 66 % ;
   - tous les parents de la planche nomment leur tête et leurs pattes, par exemple `Head_M`, `hero_head`, `head_Jnt_4`, `backHip_R`, `hero_Rthigh`.
5. **Ma recommandation : apparier d'abord par régions, puis chaîne par chaîne à l'intérieur de chaque région, avec le coût complet de CharacterMixer** (option B, §4).
   - Les régions viennent des noms quand ils existent. Sinon, de règles géométriques à la Muses, celles que `parts_of` contient déjà en partie.
   - Le chemin bassin → tête est toujours apparié avec celui de l'autre parent : une chimère n'a qu'une tête, sauf si on le demande.
   - Les noms servent aussi de vérité terrain gratuite pour mesurer la précision de la règle géométrique, comme le font les 36 couples annotés de CharacterMixer.

## 1. Ce que le projet a mesuré

**Diagnostic** (scripts `dbg_dup.py` et `dbg_sweep.py` du bloc-notes de session, sur les 6 couples de `build/local_sdedit/plate.json`).

| Couple | Chaînes A / B | Chaînes appariées | Tête appariée | Pattes au sol appariées |
|---|---|---|---|---|
| chien × poule | 13 / 40 | 4 | non | 0 / 2 |
| 6e6920f4 × 2957e37e | 36 / 26 | 5 | non | 0 / 6 |
| ad497d63 × 60d8d0b6 | 14 / 17 | 4 | non | 0 / 4 |
| souris × abeille | 8 / 20 | 3 | non | 0 / 5 |
| d3ea521c × fdf7dd8a | 11 / 15 | 3 | non | 2 / 2 |
| 8fd5b28b × 149af3d8 | 32 / 33 | 3 | non | 0 / 3 |

Avec un prix du « non apparié » de 1,0, 1,5 ou 2,5 au lieu de 0,6, on apparie un peu plus de chaînes, au plus 13, et quelques pattes. **Mais toujours aucune tête.**

**Pourquoi, sur l'exemple chien × poule.**
- Le chemin de la tête du chien passe par 5 chaînes : bassin, colonne, colonne, cou + oreilles (11 os en dessous), tête. Celui de la poule en a 4 : bassin, corps, cou, tête (1 os).
- Le cou du chien ne peut pas être apparié à la tête de la poule, car la règle `DESC_RATIO` l'interdit (11 > 3 × 1 + 2).
- La tête du chien, atteinte « à travers » son cou, coûte 0,75 face à celle de la poule. Or laisser une chaîne profonde sans partenaire est gratuit dans notre algorithme, et l'autre ne coûte que 0,6. Le non-appariement gagne.
- Pour les pattes, la distance absolue (départ + bout + différence de longueur) entre deux pattes équivalentes d'espèces différentes vaut 1,0 à 1,4, au-dessus de 0,6.

## 2. Ce que fait la littérature

### 2.1 Apparier des os pour mélanger deux personnages

**CharacterMixer** (Zhan, Fu, Ritchie ; Eurographics 2024) est le travail le plus proche du nôtre. Il interpole deux personnages riggés de topologies différentes, avec un squelette unifié. Son appariement reprend l'algorithme hiérarchique de mélange de mises en page de Xu et al. et sort des paires 1-1 et 1-rien, résolues par l'algorithme hongrois.

- **Coût feuille-feuille** : |l_s − l_d| + ‖h_s − h_d‖ + |j_s − j_d| + 𝟙[octants différents]. On y trouve la longueur, la position de la tête de l'os, le niveau hiérarchique, et l'octant autour des axes de l'os racine. Les auteurs écrivent que l'octant permet d'apparier le bras d'un bipède à la patte avant d'un quadrupède, malgré des positions différentes.
- **Coût de branche** : il est construit récursivement à partir des feuilles, plus un terme de direction, la similarité cosinus des directions vers la racine (poignets contre chevilles). **Sans ce terme, la précision tombe de 0,86 à 0,17.** Position, hiérarchie et octant seuls donnent 0,64.
- **Coût du rien** : α · longueur de la feuille, avec α = −0,05 · min(|S|,|D|) + 0,15 · ||S| − |D|| + 1,5. Ce coefficient a été ajusté par régression sur 15 couples annotés. Il est plus élevé quand les deux squelettes ont des tailles très différentes.
- **Chaînes vides → 1-n** : après l'appariement, deux chaînes restées sans partenaire sous une paire déjà appariée sont appariées entre elles. Exemple : une tête d'un os contre une tête de quatre os donne une paire 1-1 pour le premier os et 1-n pour le reste. C'est exactement notre cas cou + tête du chien contre tête de la poule.
- **Évaluation** : 31 couples justes sur 36 (86 %) contre des correspondances annotées par des artistes. Échecs reconnus : squelettes radicalement différents (chat → araignée), corrigés à la main dans une interface.

**Le brevet US 7 423 656** (morphing de squelettes) et **le morphing guidé par squelette de Wu et al.** (GMOD 2016) font de même : un os s'apparie à un os ou à un os nul, et des nœuds de squelette sont appariés par vote (méthode « electors voting » d'Au et al.) pour contraindre la correspondance dense entre chien et éléphant.

### 2.2 Étiqueter les régions du corps

- **Muses** (arXiv 2601.03256, 2026) nettoie le squelette, puis étiquette les sous-squelettes par règles.
  - La racine est le nœud du bassin. Les pattes sont les feuilles basses.
  - La jonction du tronc se trouve le long de l'orientation dominante. Les paires symétriques qui en partent deviennent pattes ou ailes, et le reste devient la tête. Les poissons sont « corps seul ».
  - Un modèle de langage assemble ensuite les régions. Taux d'échec : 5 à 8 % pour la classification.
  - Pas de mécanisme anti-doublon : on obtient deux têtes seulement si on les demande.
- **Rigel3D** (arXiv 2605.13129, 2026) ajoute à un prédicteur de rig un module d'**étiquetage des articulations en vocabulaire libre**, dans un espace partagé vision-langage. Le but déclaré est justement le reciblage.
- **UniRig, Puppeteer, Anymate** (2025) prédisent squelettes et poids de peau pour des créatures quelconques, mais sans nommer les régions. Ils ne règlent pas notre problème.

### 2.3 Reciblage de mouvement entre topologies différentes

Le reciblage a besoin de la même chose que nous : savoir quelle partie d'un squelette correspond à quelle partie de l'autre.

- **Skeleton-Aware Networks** (Aberman et al., SIGGRAPH 2020) ramène des squelettes **homéomorphes** (mêmes bouts de chaîne, nombres d'os différents) à un squelette primal commun par regroupement d'os. Cela ne marche pas entre humain et quadrupède à queue.
- **Masked Pose Modeling** (Martinelli et al., ECCVW 2024) traite le cas non homéomorphe, humain vers quadrupède, en apprenant à reconstruire des articulations masquées.
- **PALUM** (arXiv 2601.07272, 2026) regroupe les articulations en **six régions sémantiques** (tronc, deux jambes, deux bras, tête). Il transfère le mouvement région par région, par attention, avec une cohérence cyclique. Les auteurs posent explicitement que le problème est une correspondance fonctionnelle de régions, pas d'articulations.
- **Motion2Motion** (arXiv 2508.13139, 2025) se contente d'une **correspondance clairsemée**, donnée par l'utilisateur ou proposée automatiquement. Il remonte chaque chaîne sur une longueur maximale et compare les directions unitaires des os par cosinus, la meilleure paire étant proposée.
- **WalkTheDog** (SIGGRAPH 2024) contourne le squelette par une variété de phase commune aux bipèdes et aux quadrupèdes. **UMR** (arXiv 2609.02134, 2026) remplace la correspondance de squelette par une correspondance dense de nuages de surface.
- **Tendance commune** : abandonner les correspondances articulation à articulation faites à la main pour des **correspondances de régions**, apprises ou déduites, ou des correspondances de surface.

### 2.4 Correspondance de formes à structure variable

- **Appariement de graphes de squelette** (distance d'édition d'arbres, graphes de chocs, Torsello) : les revues soulignent son **instabilité** quand la structure du squelette change. C'est notre cas, avec des colonnes coupées en 2 ou en 5 chaînes. Bai et Latecki (« path similarity ») comparent plutôt les chemins géodésiques entre extrémités, plus robustes. Les « bone graphs » de Macrini et al. régularisent l'axe médian pour obtenir des parties stables.
- **Correspondances floues et gabarits par parties** (Kim et al., SIGGRAPH 2012 et 2013) : relier des formes très diverses passe par des correspondances graduées et par des gabarits de parties, testés notamment sur des quadrupèdes.
- **PartField** (arXiv 2504.11451, 2025) : un champ de caractéristiques appris donne des correspondances de parties justes même entre topologies très différentes, et entre animaux en poses différentes.

## 3. Pourquoi notre appariement échoue, au regard de la littérature

| Ingrédient | CharacterMixer / littérature | Chez nous (`chimera.py`) | Effet |
|---|---|---|---|
| Comparaison des chaînes | position + longueur + **niveau hiérarchique + octant** | départ + bout + longueur, en absolu | pattes équivalentes trop « loin » |
| Coût de branche récursif | oui, **décisif** (0,17 → 0,86) | non | le cou du chien ignore qu'il porte une tête |
| Direction vers la racine | oui | non | idem |
| Prix du « rien » | proportionnel à la longueur, plus haut si tailles différentes | fixe, 0,6, et **gratuit** pour une chaîne profonde | le non-appariement gagne presque toujours |
| Interdits durs | aucun cité | sol ≠ sol, appendice ≠ appendice, sous-arbres de tailles trop différentes, côtés opposés | `DESC_RATIO` coupe toute la descente vers la tête |
| Chaînes vides → 1-n | oui, sous une paire appariée | partiel : `MAX_SKIP` traverse 2 chaînes de tronc | têtes en 1 os contre 4 os non réunies |
| Régions du corps | Muses, PALUM, Rigel3D | `parts_of` trouve la tête **après** la fusion, pour les poids, pas pour apparier | les doublons passent |

## 4. Les options, de la moins chère à la plus chère

- **A. Remettre le coût complet de CharacterMixer**, sans régions.
  - Changements : octant, niveau hiérarchique, coût de branche récursif avec direction vers la racine, prix du rien proportionnel à la longueur, chaînes vides réunies en 1-n, suppression de `DESC_RATIO`.
  - Coût : environ une journée. Pur numpy, et le portage navigateur reste possible.
  - Limite : 86 % de couples justes chez eux, sur des personnages de jeu plus proches entre eux que nos paires inter-espèces. Rien n'**interdit** encore deux têtes.
- **B. Régions d'abord, puis A à l'intérieur de chaque région** (recommandée).
  1. Étiqueter chaque chaîne : tronc, cou-tête, queue, membre avant, membre arrière, aile, appendice.
     - Source 1 : les noms d'os, quand ils existent (90 % des humanoïdes, 67 % des animaux pour la tête). Mots déjà en usage dans `data/axl/head.py` ; à ajouter : `leg`, `thigh`, `hip`, `arm`, `shoulder`, `wing`, `tail`, avec les préfixes avant/arrière et gauche/droite.
     - Source 2, en repli : les règles géométriques de Muses, et `parts_of`, qui sait déjà trouver la tête et les paires miroir.
  2. **Apparier toujours le chemin bassin → tête** des deux parents. La fusion sait déjà gérer des colonnes coupées différemment, par les chaînes virtuelles. Résultat : une seule tête, toujours fusionnée.
  3. Apparier les membres par région (avant avec avant, arrière avec arrière, ailes avec ailes), puis par le coût de A. Quand une région manque chez un parent, se replier sur la région voisine : les pattes de la poule vont avec les pattes **arrière** du chien.
  4. Les membres en surnombre restent en 1-rien et s'effacent avec le poids de leur parent : pattes avant du chien chez un chien-poule, deux pattes de plus chez l'abeille. C'est la règle déjà retenue le 2026-11-02 ; à confirmer par l'utilisateur.
  - Coût : un à deux jours, plus une planche.
- **C. Correspondance par la surface** (PartField, UMR).
  - Méthode : apparier les régions par les champs de caractéristiques de la forme, plus par le squelette.
  - Avantage : marche sans noms ni règles.
  - Inconvénients : il faut un modèle de caractéristiques (PartField est entraîné sur des objets génériques), c'est lourd dans le navigateur, et il faut encore passer des régions aux chaînes.
- **D. Correspondance apprise** (Masked Pose Modeling, PALUM).
  - Exige des paires annotées ou du mouvement, que nous n'avons pas. Hors de portée pour l'instant.
- **E. Correction à la main**, comme CharacterMixer pour ses échecs.
  - Utile dans la visionneuse : l'utilisateur choisit quelle patte va avec quelle patte.
  - Ce n'est pas un remède pour le mode aléatoire.

## 5. Évaluer l'appariement

CharacterMixer mesure son appariement contre 36 couples annotés par des artistes. **Nos noms d'os donnent la même chose gratuitement** : sur les couples dont les deux parents nomment tête, membres avant et arrière, l'appariement géométrique (option A, ou le repli de B) est juste quand il relie les chaînes de même étiquette.

Trois mesures proposées :
1. **Tête unique** : part des chimères dont le squelette fusionné n'a qu'un chemin vers une tête. Objectif : 100 %.
2. **Pattes appariées** : min(pattes A, pattes B) paires au sol.
3. **Précision contre les noms**, sur un échantillon de couples tirés au hasard dans le test.

Il faut aussi refaire la planche (corrélation poids / part, contrôle 100/0) pour vérifier qu'apparier plus ne fait pas perdre la reconnaissance des parents.

## Ce que j'en conclus (avis du rédacteur)

L'erreur ne vient pas de l'idée d'apparier des chaînes : CharacterMixer montre qu'elle marche. Elle vient de deux écarts.

1. Notre coût a perdu les termes « sémantiques » (hiérarchie, octant, branche, direction vers la racine), qui font à eux seuls passer CharacterMixer de 17 % à 86 %.
2. Nos interdits durs et notre prix du rien bas font du « pas de partenaire » la réponse par défaut.

La littérature récente va plus loin : entre espèces différentes, elle raisonne d'abord en régions du corps. Nous avons ce qu'il faut pour le faire à bas coût, avec des noms d'os pour deux tiers des animaux et presque tous les humanoïdes, et des règles géométriques déjà écrites pour le reste.

Je propose donc l'option B, avec le coût de A à l'intérieur des régions. Je l'écrirais en commençant par des tests sur les couples de la planche : une tête, des pattes appariées. Je mesurerais ensuite sa précision contre les noms, puis je referais la planche SDEdit à t0 = 0,3.

## 6. Résultats de l'option B (2026-11-08, commit 22adffd)

**Ce qui a été fait.**

- **Régions par les noms** : `data/axl/regions.py`. Les noms sont lus mot par mot, et non lettre par lettre : « forearm » n'est pas une oreille.
- **Alignement des colonnes** : les deux chemins racine → tête sont toujours appariés, donc une seule tête. Le coût combine deux termes :
  - la position des bouts de chaîne le long de l'axe du corps, mesurée de l'arrière vers la tête, et non le long du chemin (un long cou ne décale plus tout) ;
  - le fait que les deux chaînes portent, ou non, des membres.
- **Troncs en branche** : un thorax d'insecte ou un bassin à côté de la colonne compte comme corps. Ces troncs sont appariés entre eux d'abord.
- **Appariement des membres entiers** : algorithme hongrois sur un coût à la CharacterMixer (accroche le long du corps, direction, portée, sol), avec un bonus quand les deux parents nomment la même région, et un interdit quand les régions s'opposent (queue contre patte, aile contre patte). Seuls les couples dont les accroches se rejoignent dans l'arbre de l'enfant sont candidats.
- **En dessous de chaque paire de membres**, l'ancien appariement chaîne par chaîne s'applique (doigts, orteils).
- **Tête géométrique**, quand rien n'est nommé : chaîne centrale de préférence. Elle est juste dans 87 % des cas au lieu de 78 % (347 animaux nommés).

**Mesure : 300 couples tirés au hasard parmi les animaux du test qui nomment leur tête.**

Part des membres que les deux parents nomment dans la même région, appariés ensemble :

| Appariement | Têtes | Queues | Ailes | Membres avant | Membres arrière | Appariés entre régions différentes |
|---|---|---|---|---|---|---|
| Ancien (HEAD avant 22adffd) | 60/302 | 7/45 | 0/4 | 87/397 | 151/444 | 67/397 |
| Nouveau, noms cachés | 105/302 | 21/45 | 0/4 | 177/397 | 299/444 | 192/860 |
| **Nouveau, avec les noms** | **288/302** | **43/45** | **2/4** | **351/397** | **421/444** | **0/1125** |

Sur 300 couples tirés dans tout le test (humanoïdes compris) : têtes 295/300, membres avant 546/559, membres arrière 543/563.

**Limites traitées ensuite (commit suivant 22adffd).**

1. **Racine nommée comme une tête.** Ces rigs sont ré-enracinés au bassin avant la fusion (`body_rooted`) : mêmes os, seul le sens de l'arbre change. Le nouveau point de racine est l'articulation centrale de branchement la plus éloignée de la tête.
2. **Deux chaînes virtuelles face à face.** Un tronc en branche resté sans partenaire, le thorax d'un insecte par exemple, peut maintenant être accroché au bout de la colonne virtuelle de l'autre parent (montage en série). On ne garde cette accroche que si elle permet des paires de membres moins chères. La fusion la construit, et l'enfant redonne toujours exactement chaque parent aux poids 0 et 1.
3. **Côtés gauche/droite pris par rapport au plan de la racine,** et non plus par rapport à z = 0 : certains rigs sont décalés.

Mesure, sur les mêmes 300 couples d'animaux :

| | Têtes | Queues | Ailes | Membres avant | Membres arrière |
|---|---|---|---|---|---|
| Avec les noms | 292/302 | 43/45 | 4/4 | 356/397 | 421/447 |
| Noms cachés | 154/302 (au lieu de 105) | 21/45 | 4/4 | 212/397 | 310/447 |

Toujours aucun membre apparié entre régions différentes. Sur 300 couples de tout le test : têtes 295/300, membres avant 547/559, membres arrière 551/563.

**Ce qui reste.**

- **10 têtes sur 302** : des rigs dégénérés de 3 à 7 articulations (une seule chaîne de la base à la tête), ou une araignée dont la « Head » porte les huit pattes (c'est son céphalothorax, et le garder comme racine est juste).
- **Pattes portées par un même thorax** : dans un arbre, elles pendent d'un seul point. Elles s'apparient soit aux pattes avant, soit aux pattes arrière de l'autre parent, pas aux deux à la fois.
- **Sans noms**, la tête n'est retrouvée qu'une fois sur deux chez les animaux. Les créatures mal orientées (tête vers −x ou vers le bas) trompent la règle « le plus en avant et en haut ».

## Sources

- CharacterMixer: Rig-Aware Interpolation of 3D Characters (Zhan, Fu, Ritchie, Eurographics 2024) — [arXiv 2402.15580](https://arxiv.org/abs/2402.15580), [HTML](https://arxiv.org/html/2402.15580)
- Muses: Designing, Composing, Generating Nonexistent Fantasy 3D Creatures without Training — [arXiv 2601.03256](https://arxiv.org/html/2601.03256)
- Rigel3D (étiquetage des articulations en vocabulaire libre) — [arXiv 2605.13129](https://arxiv.org/html/2605.13129)
- UniRig: One Model to Rig Them All — [arXiv 2504.12451](https://arxiv.org/abs/2504.12451v1)
- PALUM: Part-based Attention Learning for Unified Motion Retargeting — [arXiv 2601.07272](https://arxiv.org/html/2601.07272)
- Skeleton-Aware Networks for Deep Motion Retargeting (Aberman et al., 2020) — [arXiv 2005.05732](https://arxiv.org/pdf/2005.05732)
- Skeleton-Aware Motion Retargeting Using Masked Pose Modeling (Martinelli et al., ECCVW 2024) — [page du projet](https://mmlab-cv.github.io/skeleton-aware-motion-retargeting/)
- Motion2Motion: Cross-topology Motion Transfer with Sparse Correspondence — [arXiv 2508.13139](https://arxiv.org/html/2508.13139v1)
- WalkTheDog: Cross-Morphology Motion Alignment via Phase Manifolds (SIGGRAPH 2024) — [arXiv 2407.18946](https://arxiv.org/pdf/2407.18946)
- Unified Motion Retargeting for Humanoids with Learned Point Cloud Correspondence — [arXiv 2609.02134](https://arxiv.org/html/2609.02134v1)
- ReCHOIR: Contact-guided HOI Retargeting to Diverse Characters — [arXiv 2609.10982](https://arxiv.org/pdf/2609.10982)
- MoReFlow: Motion Retargeting Learning through Unsupervised Flow Matching — [arXiv 2509.25600](https://arxiv.org/html/2509.25600v2)
- Skeleton-guided 3D Shape Distance Field Metamorphosis (Wu et al., GMOD 2016) — [PDF](https://kevinkaixu.net/papers/wu_gmod16_skelmorph.pdf)
- Method and apparatus for generating morphing sequence — [US 7 423 656](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7423656)
- Path Similarity Skeleton Graph Matching (Bai, Latecki) — [PDF](https://typeset.io/pdf/path-similarity-skeleton-graph-matching-195hbaq39i.pdf)
- Bone graphs (Macrini et al., CVIU 2011) — [PDF](https://www.cs.toronto.edu/~fleet/research/Papers/MacriniCVIU2011a.pdf)
- Torsello, thèse (distance d'édition d'arbres par étiquetage par relaxation) — [PDF](https://www.dsi.unive.it/~atorsell/papers/PhD-thesis.pdf)
- Learning part-based templates from large collections of 3D shapes (Kim et al., 2013) — [rapport Princeton](https://www.cs.princeton.edu/techreports/2013/947.pdf)
- Compact Part-Based Shape Spaces for Dense Correspondences (Burghard et al.) — [arXiv 1311.7535](https://arxiv.org/pdf/1311.7535)
- PartField: Learning 3D Feature Fields for Part Segmentation and Beyond — [arXiv 2504.11451](https://arxiv.org/pdf/2504.11451)
