# État de l'art : la fusion directe est-elle la meilleure voie pour les chimères ?

Date : 2026-11-08. Branche : `feat/bone-fields`, après l'échec du générateur de codes d'os sur les créatures de validation.

**Question.** Le générateur de codes d'os ne passe pas : sur 60 créatures de validation, sa perte lointaine (`lost_far`) est de 0,615, contre 0,289 pour `appendage_v1`, et ses animaux sortent en morceaux. Faut-il en conclure que la fusion directe (champs par os mélangés sur le squelette fusionné, sans apprentissage) est la meilleure solution ? Ou bien la littérature, à jour de novembre 2026, propose-t-elle mieux ?

**Ce que ce document ne refait pas :** la correspondance des squelettes, le mode aléatoire et l'évaluation ([`État de l'art chimères.md`](État%20de%20l'art%20chimères.md), 2026-11-02), ni les pistes de l'auto-encodeur ([`État de l'art pistes d'amélioration.md`](État%20de%20l'art%20pistes%20d'amélioration.md)).

## En bref

1. **Parmi ce que le projet a mesuré, la fusion directe est la meilleure pour reconnaître les parents.** Sa corrélation poids / part perçue atteint 0,96 à 0,975, contre 0,89 pour `appendage_v1` sur squelette fusionné, 0,73 pour le générateur de codes et 0,949 pour la relecture par l'encodeur. Ses surfaces sont nettes.
2. **Mais la littérature ne la considère pas comme une solution : c'est la base que tout le monde bat.** Mélanger directement des parties ou des champs donne des collages, des coutures et des fissures. Muses, SALAD, MorphAny3D, Interp3D et VMDiff le montrent chacun dans son domaine. Les tableaux de MorphAny3D le chiffrent : FID de 150 à 409 pour les interpolations directes, contre 112 pour son mélange dans le générateur, et 87 % de préférence des utilisateurs.
3. **La recette actuelle des meilleurs travaux combine deux étapes.** D'abord une composition directe grossière, qui fixe la structure et la part de chaque parent ; ensuite une **régénération par un modèle génératif fort**, qui fond les raccords. Muses compose en 16³, puis laisse TRELLIS régénérer les détails. LION et SDEdit raffinent une forme grossière par un bruitage partiel suivi d'un débruitage.
4. **Ma conclusion : la fusion directe est la bonne première moitié, pas la solution entière.** La piste la moins chère et la mieux étayée consiste à **bruiter partiellement la chimère directe, puis la débruiter avec `appendage_v1` sur le squelette fusionné**. C'est un SDEdit. Il ne demande aucun entraînement, environ 1 h d'essai, et il pose directement la question « collé → fondu ».
5. **Les modèles 3D géants (TRELLIS et ses dérivés) donnent les plus beaux hybrides publiés, mais ils ne tiennent pas les contraintes du projet.** Il faut 30 s à 1 min par créature sur une carte de 24 Go, aucun navigateur ne peut les faire tourner, et les poids ne se contrôlent pas finement : quand les parents sont éloignés, le résultat bascule vers l'un d'eux.

---

## 1. Ce que le projet a déjà mesuré

| Méthode (planches du projet) | Corrélation poids / part perçue | Parents reconnaissables | Fusion des traits | Surface |
|---|---|---|---|---|
| Fusion directe des champs (essai 14) | 0,958 (0,975 sur les 100 créatures mémorisées) | oui | non : collages déchirés | nette |
| Relecture de la fusion par l'encodeur (piste A) | 0,949 | oui | non : parents collés, cloisons internes | nette |
| `appendage_v1` sur squelette fusionné, 2 à 4 parents | 0,89 (N parents, règle de taille relative) | oui, planche jugée « bien » | oui : la chair est régénérée | voilée |
| Générateur de codes d'os (100 créatures mémorisées) | 0,733 | non : masses gonflées | — | — |
| Générateur de codes d'os complet (validation) | non mesuré | les animaux se cassent | — | — |

**Lecture.** Le projet a déjà les deux familles de la littérature, chacune avec le défaut de l'autre. La fusion directe est nette mais elle colle les parents. `appendage_v1` fond les traits parce qu'il fait repousser la chair sur le squelette fusionné, mais sa surface est voilée. Le générateur de codes d'os devait réunir les deux qualités ; il ne passe pas sur les créatures qu'il n'a jamais vues.

## 2. Ce que fait la littérature

### 2.1 Mélange direct de parties ou de champs : la base

- **CharacterMixer** (CGF 2024) interpole linéairement les SDF des os appariés sur un squelette unifié. Le rapport du 2 novembre l'a déjà noté : c'est un morphing entre deux personnages, pas une fusion. La méthode ne vise pas à créer un être nouveau.
- **SALAD** (ICCV 2023) note que **mélanger naïvement des parties laisse des fissures aux jointures**. Il ajoute pour cela une seconde phase de diffusion qui régénère la forme à partir des parties mélangées ([arXiv 2303.12236](https://arxiv.org/pdf/2303.12236)).
- **Muses** (2026) compose les parties de plusieurs créatures par interpolation linéaire des voxels, des poids de peau et des traits. Son ablation **sans interpolation** montre des coutures, des trous et des décalages. Même avec interpolation, l'étape suivante régénère les détails (§2.3) ([arXiv 2601.03256](https://arxiv.org/html/2601.03256v2)).
- **Dans les tableaux de MorphAny3D**, les interpolations directes servent de bases de comparaison : interpolation de latents structurés, interpolation 3D et interpolation directe. Elles obtiennent un FID de 409, 348 et 151, contre 112 pour la méthode, et seulement 0,6 à 5,5 % de préférence des utilisateurs, contre 86,7 % ([arXiv 2601.00204](https://arxiv.org/html/2601.00204)).

**Établi :** aucun travail récent ne présente le mélange direct comme la sortie finale d'un générateur d'hybrides. Il sert de composition, ou de base de comparaison.

### 2.2 Mélange dans le générateur : la voie des morphings 3D récents

Ces trois travaux s'appuient sur **TRELLIS**, sans entraînement :

- **MorphAny3D** (CVPR 2026) calcule l'attention croisée séparément pour la source et pour la cible, puis mélange les deux sorties avec les poids (1−α) et α. Cela vaut pour les deux étapes de TRELLIS, structure puis détails. Les exemples passent d'une catégorie à l'autre : abeille vers biplan, éléphant vers pelleteuse, avec la trompe alignée sur le bras de la pelleteuse. Le calcul prend environ 30 s par image sur une A6000 de 24 Go, et la méthode hérite des défauts de TRELLIS sur les structures fines.
- **Interp3D** (2026) aligne les jetons d'image des deux parents, puis interpole la structure guidée par les latents de TRELLIS, puis fond les textures. Il bat MorphFlow, DiffMorpher, FreeMorph et AID sur FID, PPL et LPIPS (FID 79 contre 81 pour le meilleur concurrent), avec 54 % de préférence des utilisateurs. **Sa limite compte directement pour nous :** quand la source et la cible sont trop éloignées, le morphing **bascule vers l'un des deux bouts**. Les paires qui partagent peu de sémantique restent un problème ouvert ([arXiv 2601.14103](https://arxiv.org/html/2601.14103v1)).
- **WUKONG** (2025) pose le morphing comme un barycentre de transport optimal dans un modèle de flots, sans correspondance manuelle ([arXiv 2511.22425](https://arxiv.org/abs/2511.22425)). Le **morphing régénératif** (ICCV 2025) interpole le bruit initial, les paramètres et les conditions d'un modèle de diffusion 3D ([arXiv 2502.14316](https://arxiv.org/abs/2502.14316)).

### 2.3 Composer, puis régénérer

- **Muses** applique en trois étapes la recette qui nous concerne le plus :
  1. Il génère des parents avec TRELLIS et les rigge automatiquement avec Puppeteer.
  2. Un LLM place les parties, qui sont assemblées dans l'espace grossier 16³ de TRELLIS.
  3. Le second étage de TRELLIS régénère les latents fins, sans toucher à la géométrie grossière, à partir d'une vue retouchée par FLUX Kontext.

  Il obtient 66,7 en fidélité visuelle, contre 12,6 pour OmniPart assemblé à la main et 10,4 pour TRELLIS à partir de texte. Le calcul prend moins de 1 min par créature sur une A6000. Il échoue de 4 à 11 % du temps, plus souvent quand le squelette est complexe, et le code n'est pas annoncé comme publié.
- **LION** (NeurIPS 2022) produit des formes détaillées et variées à partir d'une forme grossière (voxels) ou bruitée, sans réentraîner ses modèles de diffusion ([arXiv 2210.06978](https://arxiv.org/pdf/2210.06978)). C'est le principe de SDEdit appliqué à la 3D : bruiter jusqu'à un temps intermédiaire, puis débruiter.
- **3D-ReGen** (2026) et **UltraShape** (2025) raffinent une géométrie grossière par un second étage de diffusion ([arXiv 2604.28134](https://arxiv.org/html/2604.28134), [arXiv 2512.21185](https://arxiv.org/pdf/2512.21185)).

### 2.4 Ce que dit le domaine de l'image

- **VMDiff** (2025) nomme exactement nos deux défauts. La **coexistence** place les deux objets côte à côte sans les intégrer, ce sont nos collages. Le **biais** laisse un parent dominer ou disparaître, comme les mélanges de codes du projet qui basculaient vers 50 %. Sa réponse : mélanger au niveau du bruit (inversion guidée par les deux parents), puis au niveau des conditions, et ajuster les poids automatiquement par une mesure d'équilibre. Il lui faut 2 min 46 s par paire ([arXiv 2509.23605](https://arxiv.org/html/2509.23605)).
- **FreeBlend** (2025) observe que les animaux se mélangent mieux que les autres catégories, mais VMDiff le trouve souvent fragmenté ([arXiv 2502.05606](https://arxiv.org/html/2502.05606)).

## 3. Ce que cela veut dire pour le projet

**Établi :**

- La fusion directe a ce que les autres méthodes peinent à obtenir : des poids qui se lisent sur la forme, avec une corrélation de 0,96 à 0,975. Interp3D et VMDiff en font précisément leur faiblesse : bascule vers un bout, dominance d'un parent.
- Elle n'a pas ce que la conception exige, la fusion des traits. Aucun travail ne l'obtient sans une étape générative.

**Déduit :**

- La meilleure voie n'est pas de remplacer la fusion directe, mais de **la garder comme composition et d'y ajouter une régénération**. C'est l'architecture de Muses, et le principe de SDEdit et de LION.
- Le projet a déjà un modèle capable de régénérer une chair continue sur un squelette fusionné : `appendage_v1`. Ses chimères fondent les traits. Ce qui leur manque, c'est la netteté et un ancrage plus fort aux parents, et la fusion directe apporte justement les deux.

### Les options, de la moins chère à la plus chère

| Option | Idée | Pour | Contre | Coût |
|---|---|---|---|---|
| **A. Direct + SDEdit avec `appendage_v1`** | Nuage de la chimère directe, bruité jusqu'à un temps t₀, puis débruité par `appendage_v1` sur le squelette fusionné (présences et z des parents comme aujourd'hui) | Sans entraînement. t₀ règle le compromis : bas, on garde la netteté et les parts ; haut, on fond davantage. Directement la recette composer → régénérer | Le voile d'`appendage_v1` revient à t₀ élevé. Le modèle a été entraîné avec du bruit apparié par OT, et le départ d'un mélange bruité est hors de cette distribution | Une option de départ dans `CreatureFlow.sample` (quelques lignes, avec test), puis une planche : environ 1 h |
| **B. Mélange dans l'attention de `CreatureDiT`** (à la MorphAny3D) | Les mémoires d'articulations des deux parents, pondérées dans l'attention croisée | Sans entraînement | Risque de fantômes déjà noté le 2 novembre ; ne règle pas la netteté | Faible |
| **C. Mélange au niveau du bruit** (à la VMDiff) | Inverser les deux parents vers leur bruit avec `appendage_v1`, mélanger les bruits, débruiter sur le squelette fusionné | Garde mieux les traits de chaque parent qu'un bruit neuf | Inversion approximative avec un flot à 10 pas | Faible à moyen |
| **D. Apprendre sur des squelettes fusionnés** | Entraîner un second étage qui régénère des chimères directes, comme SALAD entraîne le sien sur des parties mélangées | La seule voie apprise vers une fusion nette | Le générateur de codes ne tient déjà pas sur les vraies créatures ; pas de vérité terrain pour une chimère | Élevé |
| **E. Pipeline TRELLIS** (Muses, MorphAny3D, Interp3D) | Générer les hybrides avec un modèle 3D géant, puis les rigger automatiquement | Les plus beaux hybrides publiés | 30 s à 1 min par créature sur 24 Go, pas de navigateur, pas de curseurs en direct, bascule vers un parent quand les parents sont éloignés, données d'entrée en images | Très élevé, hors des contraintes du projet |

## Ce que j'en conclus (avis du rédacteur)

**La fusion directe est la meilleure méthode mesurée pour garder les parents, mais pas la meilleure solution aux chimères.** L'état de l'art est net : un mélange direct, de champs ou de parties, donne un collage, et la fusion vient toujours d'une étape générative qui régénère la forme composée. Le projet avait les deux pièces séparément, sans les avoir enchaînées.

**Ma recommandation :**

1. **Option A d'abord.** On part de la chimère directe, on applique un SDEdit avec `appendage_v1`, et on balaie t₀ (par exemple 0,3, 0,5 et 0,7) sur les mêmes recettes que les planches précédentes. On mesure la corrélation poids / part perçue, le contrôle 100/0 et la planche. Si une valeur de t₀ garde une corrélation proche de 0,95 et fond les raccords, c'est la méthode de l'étape 3, et elle tourne avec des modèles qui existent déjà.
2. **Option C ensuite**, si A perd trop de chaque parent.
3. **Arrêter le générateur de codes d'os** dans sa forme actuelle ; sa planche de chimères ne m'apparaît pas nécessaire.
4. **Ne pas aller vers TRELLIS** tant que l'objectif reste des curseurs en direct dans le navigateur. Il ne redeviendrait pertinent que pour une galerie de chimères calculées à l'avance.

**Ce que je n'avais pas vu avant cette recherche :** le projet a cherché un seul modèle qui fasse à la fois la netteté et la fusion. Les meilleurs travaux de 2026 séparent ces deux rôles : une composition directe qui fixe la structure et les parts, puis un générateur qui ne fait que régénérer.

## Sources

- MorphAny3D (CVPR 2026) : [arXiv 2601.00204](https://arxiv.org/html/2601.00204)
- Interp3D (2026) : [arXiv 2601.14103](https://arxiv.org/html/2601.14103v1)
- WUKONG (2025) : [arXiv 2511.22425](https://arxiv.org/abs/2511.22425)
- Textured 3D Regenerative Morphing (ICCV 2025) : [arXiv 2502.14316](https://arxiv.org/abs/2502.14316) ; [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Yang_Textured_3D_Regenerative_Morphing_with_3D_Diffusion_Prior_ICCV_2025_paper.html)
- Muses (2026) : [arXiv 2601.03256](https://arxiv.org/html/2601.03256v2)
- SALAD (ICCV 2023) : [arXiv 2303.12236](https://arxiv.org/pdf/2303.12236)
- LION (NeurIPS 2022) : [arXiv 2210.06978](https://arxiv.org/pdf/2210.06978) ; [page du projet](https://research.nvidia.com/labs/toronto-ai/LION)
- 3D-ReGen (2026) : [arXiv 2604.28134](https://arxiv.org/html/2604.28134)
- UltraShape 1.0 (2025) : [arXiv 2512.21185](https://arxiv.org/pdf/2512.21185)
- VMDiff (2025) : [arXiv 2509.23605](https://arxiv.org/html/2509.23605)
- FreeBlend (2025) : [arXiv 2502.05606](https://arxiv.org/html/2502.05606) ; [GitHub](https://github.com/WiserZhou/FreeBlend)
- Velocity-Space 3D Asset Editing (2026) : [arXiv 2605.07385](https://arxiv.org/pdf/2605.07385)
- FreeArt3D : [ACM](https://dl.acm.org/doi/10.1145/3757377.3763845)
- Mix3D : [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3565970.3567686)
- UniRig : [arXiv 2504.12451](https://arxiv.org/abs/2504.12451v1) ; [GitHub](https://github.com/VAST-AI-Research/UniRig)

Reprises : CharacterMixer et les résultats du projet ([`État de l'art chimères.md`](État%20de%20l'art%20chimères.md), [`Bilan auto-encodeur champs par os.md`](Bilan%20auto-encodeur%20champs%20par%20os.md)).
