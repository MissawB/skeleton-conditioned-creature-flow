# Fusion des squelettes (prototype de chimère) — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fusionner deux squelettes étendus de topologies différentes selon un poids `w`, générer la chimère avec `appendage_v1` sans réentraînement, et produire une planche ainsi que des mesures (continuité, part perçue).

**Architecture:**
- `data/axl/chimera.py` est en numpy pur. Il découpe chaque squelette en chaînes, les apparie de façon hiérarchique (algorithme hongrois avec option « non appariée » et règles dures), puis construit un enfant de topologie constante :
  - pour les chaînes appariées, union des paramètres d'arc puis interpolation linéaire ;
  - pour les chaînes non appariées, rétrécissement vers leur attache selon la présence.
- `scripts/chimera_plates.py` lit le code de chaque parent sur son nuage après effacement de ses parties, mélange les codes en les renormalisant, génère avec un bruit partagé, puis mesure et dessine.

**Tech Stack:** Python 3.12 (`.venv`), numpy, scipy (`linear_sum_assignment`), torch, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-11-02-fusion-squelettes-design.md`

## Global Constraints

- Toujours le Python de `.venv` : `.venv/Scripts/python -m pytest …`. Le Python système n'a pas CUDA.
- Modèle : `checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt`, configuration `configs/appendage_config.yaml`.
- Aucun entraînement et aucune modification de `models/`.
- `data/axl/chimera.py` n'importe que numpy et scipy, pour rester portable en JS.
- Les os d'appendice ne sont jamais retirés en silence. Une chaîne non appariée garde ses articulations, avec une présence égale au poids de son parent.
- La topologie de l'enfant (nombre d'articulations et parents) ne dépend pas de `w`.
- Les règles d'appariement sont identiques pour tous les couples, sans réglage par couple.
- Le travail se fait sur la branche `feat/chimera-fusion`, créée depuis le HEAD actuel (`feat/bone-fields`). Les fichiers non suivis `.playwright-mcp/` et `bench/webgpu/sample_axl_v4.json` ne sont jamais ajoutés.
- Les textes destinés à l'utilisateur (planche, `docs/resultats.md`) sont en français. Le code et les commentaires sont en anglais, comme dans le dépôt.

## Review Focus

1. **Un parent sans aucun branchement** (serpent, ver) : une seule chaîne. La fusion doit marcher, et la seule paire possible est racine–racine. → test `test_fuse_single_chain_parent` (tâche 3).
2. **Deux parents identiques** (A = B) : l'enfant doit être A pour tout `w`, toutes ses chaînes appariées. → test `test_fuse_same_parent_is_identity` (tâche 3).
3. **Des articulations confondues** (os de longueur nulle, fréquents dans les rigs) : le paramètre d'arc ne doit pas diviser par zéro ni produire de NaN. → test `test_arc_params_with_zero_length_bone` (tâche 3).
4. **Un parent presque entièrement non apparié à petit poids** : son nuage effacé peut devenir vide. La lecture du code doit alors retomber sur le nuage entier, comme dans `measure_presence`. → test `test_faded_cloud_falls_back_when_everything_fades` (tâche 4).
5. **Une chaîne au milieu de l'axe Z** (queue, cou, colonne, avec |z| petit) : la règle gauche/droite ne doit pas l'empêcher de s'apparier. → test `test_match_allows_centre_chains_whatever_their_sign` (tâche 2).

---

### Task 1: Chaînes et descripteurs

**Files:**
- Create: `data/axl/chimera.py`
- Test: `tests/test_chimera.py`

**Interfaces:**
- Produces:
  - `Skeleton` (dataclass) : `joints: np.ndarray (J,3) float64`, `parents: np.ndarray (J,) int64` (racine = −1), `appendage: np.ndarray (J,) bool`.
  - `Chain` (dataclass) :
    - `nodes: np.ndarray` : indices d'articulations, du haut vers le bas ;
    - `attach: int` : `parents[nodes[0]]`, −1 pour la chaîne racine ;
    - `parent: int` : indice de la chaîne parente, −1 pour la racine.
  - `split_chains(parents: np.ndarray) -> list[Chain]` : la chaîne racine est en position 0, puis l'ordre est un parcours en largeur. Une chaîne commence à la racine ou à un enfant d'une articulation à 0 ou au moins 2 enfants (ou d'une fin de chaîne). Elle descend tant que l'articulation a exactement 1 enfant, et s'arrête, bornes comprises, sur une articulation à 0 ou au moins 2 enfants.
  - `chain_features(skel: Skeleton, chains: list[Chain]) -> list[dict]` : pour chaque chaîne, un dictionnaire avec :
    - `start` (3,) : position de l'attache, ou du premier nœud pour la racine ;
    - `end` (3,) ;
    - `length` : longueur de la polyligne attache + nœuds ;
    - `side` : z moyen des nœuds ;
    - `descendants` : nombre d'articulations du sous-arbre de `nodes[0]` ;
    - `ground` : `end[1] < y_min + GROUND_FRAC * (y_max − y_min)`, avec `GROUND_FRAC = 0.1` ;
    - `appendage` : `skel.appendage[nodes].all()`.

- [ ] **Step 1: Write the failing tests.** Squelette jouet partagé par tous les tests du fichier : un quadrupède de 14 articulations.

```python
# root 0 -> spine 1 -> neck 2 -> head 3 ; root 0 -> tail 4 -> 5 ;
# legs: 1 -> 6 -> 7 (front L, z>0), 1 -> 8 -> 9 (front R), 0 -> 10 -> 11 (hind L), 0 -> 12 -> 13 (hind R)
DOG_PARENTS = np.array([-1, 0, 1, 2, 0, 4, 1, 6, 1, 8, 0, 10, 0, 12])
```

(Les positions sont écrites dans le test : pieds à y = −1, tête à y = 0.5, pattes gauches à z = +0.2, droites à z = −0.2.)

  - `test_split_chains_cuts_at_branches` : on vérifie
    - `[c.nodes.tolist() for c in split_chains(DOG_PARENTS)][0] == [0]` ;
    - l'ensemble des chaînes vaut `{(0,), (1,), (2,3), (4,5), (6,7), (8,9), (10,11), (12,13)}` ;
    - le parent de la chaîne `(2,3)` est la chaîne `(1,)` ;
    - l'attache de `(2,3)` vaut 1.
  - `test_split_chains_single_chain` : `split_chains(np.array([-1, 0, 1, 2]))` donne une seule chaîne `[0,1,2,3]`.
  - `test_chain_features_ground_side_and_appendage` : les chaînes des pattes ont `ground` vrai, la tête et la queue l'ont faux ; la patte avant gauche a `side > 0` ; une chaîne d'appendice (drapeaux vrais sur ses nœuds) a `appendage` vrai ; la chaîne `(1,)` a `descendants == 7`.

- [ ] **Step 2: Run, expect FAIL** (`ModuleNotFoundError: data.axl.chimera`)

Run: `.venv/Scripts/python -m pytest tests/test_chimera.py -v`

- [ ] **Step 3: Implement** `Skeleton`, `Chain`, `split_chains` and `chain_features` in `data/axl/chimera.py`. Le module commence par une docstring qui renvoie au spec. `_children` est déjà dans `data/axl/augment.py`, mais `chimera.py` doit rester autonome : on réécrit la petite fonction des enfants.

- [ ] **Step 4: Run, expect PASS**

- [ ] **Step 5: Commit.** Créer la branche si ce n'est pas fait : `git switch -c feat/chimera-fusion`. Ajouter aussi le spec et ce plan.

```bash
git add data/axl/chimera.py tests/test_chimera.py docs/superpowers/specs/2026-11-02-fusion-squelettes-design.md docs/superpowers/plans/2026-11-02-fusion-squelettes.md
git commit -m "feat: chains and geometric descriptors of a skeleton (chimera fusion, step 1)"
```

---

### Task 2: Appariement hiérarchique des chaînes

**Files:**
- Modify: `data/axl/chimera.py`
- Test: `tests/test_chimera.py`

**Interfaces:**
- Consumes: `Skeleton`, `Chain`, `split_chains`, `chain_features` (tâche 1).
- Produces: `match_chains(a: Skeleton, ca: list[Chain], b: Skeleton, cb: list[Chain], unmatched_cost: float = UNMATCHED_COST) -> dict[int, int]`. Le résultat associe un indice de chaîne de A à un indice de chaîne de B. La racine est toujours appariée (`{0: 0, …}`). Une chaîne absente du dictionnaire n'est pas appariée, et sa descendance non plus.

**Algorithm (decided by the spec):**
- On part des paires de racines.
- Pour chaque paire appariée `(i, j)`, on prend les chaînes filles de `i` (dans A) et de `j` (dans B) et on résout par `linear_sum_assignment` une matrice de coûts carrée `(n+m)×(n+m)` :
  - le bloc réel vaut `cost(fa, fb)` ;
  - le bloc « non appariée » vaut `unmatched_cost` sur la diagonale et `BIG` ailleurs ;
  - le bloc fictif × fictif vaut 0.
- On recommence avec chaque nouvelle paire.
- `cost = ‖start_a − start_b‖ + ‖end_a − end_b‖ + |length_a − length_b|`.
- `BIG` (règle dure) s'applique dans quatre cas :
  - `ground` est différent ;
  - `appendage` est différent ;
  - `max(desc_a, desc_b) > DESC_RATIO * min(desc_a, desc_b) + 2`, avec `DESC_RATIO = 3` ;
  - les côtés sont opposés alors que les deux `|side| > SIDE_EPS`, avec `SIDE_EPS = 0.05`.
- `UNMATCHED_COST = 0.6` est la valeur de départ. Le constructeur l'ajuste une seule fois, pour tous les couples (spec §6).

- [ ] **Step 1: Write the failing tests**
  - `test_match_same_skeleton_matches_every_chain` : `match_chains(dog, cd, dog, cd)` associe chaque chaîne à elle-même.
  - `test_match_bird_wings_stay_unmatched` : on construit un oiseau jouet (racine, colonne, cou-tête, queue, 2 pattes au sol, 2 ailes horizontales à y = 0.3, z = ±0.6, jamais au sol). Contre le chien : les ailes ne figurent pas dans les valeurs du dictionnaire ; les 2 pattes de l'oiseau sont appariées à des pattes du chien du même côté ; 2 pattes du chien ne sont pas appariées.
  - `test_match_never_crosses_sides` : sur chien contre chien miroir (z inversé), une patte gauche n'est jamais appariée à une patte droite. Elle peut rester non appariée.
  - `test_match_allows_centre_chains_whatever_their_sign` : une queue à z = +0.01 contre une queue à z = −0.01 est appariée.
  - `test_match_appendage_only_with_appendage` : une chaîne d'appendice placée exactement sur une patte de l'autre squelette n'est pas appariée à cette patte.

- [ ] **Step 2: Run, expect FAIL** (`ImportError: match_chains`)

- [ ] **Step 3: Implement** `match_chains` as specified above.

- [ ] **Step 4: Run, expect PASS**

- [ ] **Step 5: Commit** — `git commit -am "feat: hierarchical chain matching with an unmatched option and structural rules (chimera fusion, step 2)"`

---

### Task 3: L'enfant

**Files:**
- Modify: `data/axl/chimera.py`
- Test: `tests/test_chimera.py`

**Interfaces:**
- Consumes: tâches 1 et 2.
- Produces:
  - `Child` (dataclass) :
    - `joints (K,3)`, `parents (K,)`, `presence (K,) float32` ;
    - `origin_a (K,) int` et `origin_b (K,) int` : l'articulation du parent placée exactement à cette position aux extrémités, ou −1 ;
    - `presence_a (J_A,)` et `presence_b (J_B,)` : la présence que chaque articulation de chaque parent a dans l'enfant ;
    - `matched: dict[int, int]` ;
    - `from_a (K,) bool` : vrai si l'articulation vient d'une chaîne non appariée de A (sert à colorer la planche).
  - `fuse(a: Skeleton, b: Skeleton, w: float, presence_curve=lambda p: p) -> Child` : la topologie (`parents`, `K`) ne dépend que de `a` et `b`, jamais de `w`.
  - `arc_params(points: np.ndarray) -> np.ndarray` : longueur d'arc cumulée normalisée dans [0, 1] de la polyligne, de même taille que `points`. Si la longueur totale est nulle, elle vaut `linspace(0, 1)`.

**Algorithm (decided by the spec):**
- **Chaînes appariées `(i, j)`.**
  - La polyligne de A est la position de l'attache (ou du premier nœud pour la racine) suivie des nœuds ; même chose pour B.
  - `T` = union triée des paramètres des nœuds de A et de B. On exclut le 0 de l'attache, sauf pour la racine qui garde le sien. On fusionne les valeurs à moins de `1e-3` d'écart, en gardant celle de A.
  - Position de l'enfant en chaque `t ∈ T` : `w·A(t) + (1−w)·B(t)`, par interpolation linéaire sur la polyligne.
  - Les nœuds de la chaîne enfant sont chaînés dans l'ordre de `T`. Le premier nœud a pour parent le dernier nœud de la chaîne enfant parente.
  - `origin_a` et `origin_b` sont renseignés aux paramètres d'origine.
  - Présence 1.
- **Chaînes non appariées de A, avec toute leur descendance.**
  - `p = presence_curve(w)`.
  - Chaque articulation `k` du sous-arbre est placée en `attache_enfant + p·(a.joints[k] − a.joints[attache_A])`. `attache_enfant` est la position dans l'enfant de l'articulation d'attache de A (`origin_a`).
  - Les parents et la présence `p` sont recopiés.
  - Même règle pour B, avec `1 − w`.
- `presence_a` vaut 1 sur les chaînes appariées et `presence_curve(w)` sur les non appariées ; `presence_b` de même, avec `1 − w`.

- [ ] **Step 1: Write the failing tests**
  - `test_arc_params_with_zero_length_bone` : `arc_params` sur `[[0,0,0],[0,0,0],[1,0,0]]` est fini, croissant au sens large, et commence à 0 et finit à 1 ; sur trois points confondus, il vaut `[0, .5, 1]`.
  - `test_fuse_topology_does_not_depend_on_w` : pour `w ∈ {0, 0.3, 1}` sur chien–oiseau, `parents` est identique et `K` aussi.
  - `test_fuse_ends_are_the_parents` :
    - à `w = 1`, `joints[origin_a >= 0]` vaut `dog.joints[origin_a[origin_a >= 0]]` (à `1e-6` près) ;
    - toutes les articulations de A ont une origine ;
    - les articulations de l'enfant venues des chaînes non appariées de B ont une présence de 0 ;
    - les autres articulations venues de B dans les chaînes appariées sont sur les os de A, à moins de `1e-6` des segments de A ;
    - le cas `w = 0` est symétrique pour B.
  - `test_fuse_unmatched_part_shrinks_to_its_attach` : sur chien–oiseau à `w = 0.8`, les articulations des ailes ont une présence de `0.2` et sont à `0.2 ×` leur distance d'origine de l'attache fusionnée ; `presence_b` vaut 0.2 sur les ailes et 1 ailleurs ; `presence_curve=lambda p: p**2` donne 0.04.
  - `test_fuse_same_parent_is_identity` : `fuse(dog, dog, w)` redonne les articulations du chien (dans l'ordre de `origin_a`) pour tout `w`, avec `K == 14`.
  - `test_fuse_single_chain_parent` : un serpent de 5 articulations contre le chien donne un enfant fini, avec la racine appariée et toutes les chaînes non racines du chien de présence `1 − w`.
  - `test_fuse_keeps_appendage_bones` : chaque articulation d'appendice d'un parent a une origine dans l'enfant.

- [ ] **Step 2: Run, expect FAIL**

- [ ] **Step 3: Implement** `arc_params`, `Child` and `fuse` as specified above.

- [ ] **Step 4: Run, expect PASS** (puis la suite complète : `.venv/Scripts/python -m pytest -q`)

- [ ] **Step 5: Commit** — `git commit -am "feat: chimera child skeleton (arc-parameter union on matched chains, unmatched parts shrink with their parent's weight)"`

---

### Task 4: Codes des parents, génération et mesures

**Files:**
- Create: `scripts/chimera_plates.py`
- Test: `tests/test_chimera_plates.py`

**Interfaces:**
- Consumes: `Skeleton`, `fuse`, `Child` ; `AXLDataset.deformed(i, rng, params=…)`, `ds._area(raw)`, `resample` (`data/axl/augment.py`), `DeformParams.identity` ; `load_flow` (`scripts/evaluate_axl.py`) ; `collate_skeletons` ; `ds_original_joints` (`scripts/measure_presence.py`, à réutiliser par import).
- Produces:
  - `skeleton_of(ds, i) -> Skeleton` : squelette de repos étendu (`deformed(augment=False)`), avec `appendage = arange(J) >= ds_original_joints(ds, i)`.
  - `faded_cloud(ds, i, presence: np.ndarray, num_points: int, rng) -> np.ndarray` : `deformed(params=DeformParams.identity(J)` avec `presence)`, puis `resample` avec `ds._area`. Si `keep` est entièrement faux, on prend `keep` entièrement vrai.
  - `blend_codes(z_a: Tensor, z_b: Tensor, w: float) -> Tensor` : `z = w z_a + (1−w) z_b`, remis à la norme `w‖z_a‖ + (1−w)‖z_b‖`. Si la norme du mélange est nulle, on renvoie le mélange tel quel.
  - `perceived_share(gen, gen_a, gen_b) -> float` : `d_B / (d_A + d_B)`, avec la distance de Chamfer symétrique (`chamfer` de `scripts/parts_plates.py`, à réutiliser).
  - `continuity(clouds: list[Tensor]) -> dict` : `{"steps": [...], "max_over_median": float}`.
  - `generate_child(fm, child: Child, z, seed: int, num_points: int) -> Tensor` : génère sur le GPU avec `torch.Generator(device).manual_seed(seed)`. Le même `seed` sert pour tous les `w` d'un couple.

- [ ] **Step 1: Write the failing tests** (sans modèle, avec de petits tenseurs)
  - `test_blend_codes_keeps_the_weighted_norm` : avec `z_a = [3,0]`, `z_b = [0,4]` et `w = 0.5`, la norme vaut 3.5 ; à `w = 1`, on obtient exactement `z_a`.
  - `test_perceived_share` : un enfant égal à `gen_a` donne 1.0 ; un enfant égal à `gen_b` donne 0.0 ; un nuage à mi-chemin (translation) donne environ 0.5 à 0.05 près.
  - `test_continuity_flags_a_jump` : des nuages translatés de 0.01 à chaque pas, sauf un pas de 0.1, donnent `max_over_median > 5`.
  - `test_faded_cloud_falls_back_when_everything_fades` : sur le cache jouet de `tests/test_axl_dataset.py` (`_cache`), une présence nulle sur toutes les articulations sauf la racine donne quand même `num_points` points finis.

- [ ] **Step 2: Run, expect FAIL**

- [ ] **Step 3: Implement** the functions above in `scripts/chimera_plates.py`. Le fichier suit la forme de `scripts/measure_presence.py` : docstring, `sys.path`, `_device`, imports lourds dans `main()`. `main()` ne fait encore que l'analyse des arguments ; la tâche 5 la remplit.

- [ ] **Step 4: Run, expect PASS**

- [ ] **Step 5: Commit** — `git add scripts/chimera_plates.py tests/test_chimera_plates.py && git commit -m "feat: chimera parent codes read on the faded cloud, renormalised code blend, share and continuity measures"`

---

### Task 5: Choix des couples, planche et mesures

**Files:**
- Modify: `scripts/chimera_plates.py`
- Create (sorties) : `docs/axl/chimera.png`, `docs/axl/chimera.json`, `docs/axl/chimera_candidates.png`

**Interfaces:**
- Consumes: tâche 4.
- Produces: `COUPLES: list[tuple[str, str]]`, une liste de paires d'UUID du jeu de test écrites dans le script. Le couple chien–oiseau vient en premier.

- [ ] **Step 1: Mode `--candidates`.** Il dessine une planche des créatures de test (6×8 vignettes, nuage réel, titre = UUID court et groupe), dans deux ensembles :
  - les créatures dont un nom d'articulation contient `wing` ;
  - les animaux dont au moins 4 chaînes touchent le sol (`chain_features`).

  Sortie : `docs/axl/chimera_candidates.png`. Run: `.venv/Scripts/python scripts/chimera_plates.py --candidates`. Résultat attendu : la planche existe.

- [ ] **Step 2: Choisir les couples.** On regarde la planche, puis on écrit `COUPLES` dans le script, avec en commentaire ce qu'est chaque créature :
  - le couple 1 réunit un quadrupède (chien, loup ou proche) et un oiseau ;
  - les 4 ou 5 autres couples sont très contrastés (insecte–humanoïde, serpent ou poisson–quadrupède…), en s'aidant de `distinct_pairs` (`scripts/parts_plates.py`) ;
  - on écarte les créatures visiblement mal orientées.

  Vérification : pour chaque couple, `fuse` doit tourner. Pour le couple 1, on affiche les chaînes non appariées de l'oiseau. **Les ailes doivent en faire partie.** Sinon, on ajuste les seuils de la tâche 2 une seule fois, on relance ses tests, puis on vérifie que les tests passent toujours.

- [ ] **Step 3: Remplir `main()`.** Pour chaque couple :
  - lire les squelettes avec `skeleton_of` ;
  - pour chaque `w` de `0.0, 0.1, …, 1.0`, appeler `fuse`, lire les codes des parents (`faded_cloud` avec `child.presence_a` et `child.presence_b`, 2048 points, puis `fm.encode`), les mélanger avec `blend_codes` et générer l'enfant avec `generate_child` (`seed` = indice du couple, `--points` = 8192 par défaut) ;
  - générer aussi chaque parent sur son vrai squelette, avec son code entier ;
  - générer l'enfant 50/50 sans code.

  On enregistre dans `docs/axl/chimera.json`, pour chaque couple :
  - les UUID ;
  - les nombres d'articulations de A, de B et de l'enfant ;
  - les chaînes non appariées de A et de B ;
  - `perceived_share` pour chaque `w` (d_A et d_B mesurés par rapport aux générations sur les vrais squelettes) ;
  - `continuity` ;
  - `densify_gap_a = chamfer(enfant w=1, A sur son vrai squelette)` et `densify_gap_b` ;
  - le temps de `fuse` (ms) et le temps de génération (s).

  La planche `docs/axl/chimera.png` a une ligne par couple et les colonnes suivantes :
  1. « A (vrai squelette) » ;
  2. les enfants à `w` = 1.0, 0.8, 0.5, 0.2 et 0.0 ;
  3. « B (vrai squelette) » ;
  4. « 50/50 sans code ».

  Dans chaque vignette d'enfant, le squelette est tracé en filigrane : gris pour les chaînes appariées, bleu pour les non appariées de A, rouge pour celles de B, avec une épaisseur proportionnelle à la présence. Les titres sont en français. Le style suit `_view` de `measure_presence.py`.

- [ ] **Step 4: Lancer en arrière-plan.** Run: `.venv/Scripts/python scripts/chimera_plates.py > .superpowers/sdd/2026-11-02-chimera/run.log`. Résultat attendu : le JSON et la planche existent, et le résumé imprimé donne pour chaque couple la part perçue à 0.8, 0.5 et 0.2, `max_over_median` et `densify_gap`.

- [ ] **Step 5: Commit** — `git add scripts/chimera_plates.py docs/axl/chimera*.png docs/axl/chimera.json && git commit -m "feat: chimera plate and measures on six contrasted couples"`

---

### Task 6: Compte rendu

**Files:**
- Modify: `docs/resultats.md` (nouvelle section à la fin)

- [ ] **Step 1: Écrire la section « Premières chimères : fusion des squelettes »**, sur le modèle de la section sur la présence :
  - le protocole ;
  - un tableau par couple : part perçue à 80/20, 50/50 et 20/80, continuité (`max_over_median`), `densify_gap`, temps ;
  - la lecture de la planche face aux deux échecs (patchwork, bouillie) et à la règle « 80/20 = un chien à peine oiseau, avec de petites ailes » ;
  - ce que montre la colonne sans code ;
  - les risques du spec §7 qui se sont confirmés ;
  - la planche.

  Les chiffres viennent uniquement de `docs/axl/chimera.json`.

- [ ] **Step 2: Lancer la suite complète.** Run: `.venv/Scripts/python -m pytest -q`. Résultat attendu : tous les tests passent (276 tests existants plus les nouveaux, 1 ignoré).

- [ ] **Step 3: Commit** — `git commit -am "docs: first chimeras, skeleton fusion results"`
