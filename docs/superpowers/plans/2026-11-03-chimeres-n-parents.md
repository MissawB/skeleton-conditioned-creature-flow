# Chimères à plusieurs parents — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fusionner N parents en un squelette commun dont la topologie ne dépend que de l'ordre des parents, avec des poids tirés au hasard partie par partie. On ajoute un mode qui tire aussi les parents, puis des planches et des mesures.

**Architecture:**
- **`fuse` à deux parents** (`data/axl/chimera.py`) expose en plus, pour chaque articulation de l'enfant et pour chaque côté :
  - son rôle : absent, membre ou porteur ;
  - sa source, c'est-à-dire deux articulations du parent et une fraction entre elles.
- **Le squelette commun** (`data/axl/chimera_n.py`) se construit en appliquant `fuse` parent par parent. Ces tables de rôles et de sources sont reportées sur tous les parents déjà fusionnés.
- **La géométrie finale** sort d'une seule formule relative, articulation par articulation :

  `x_k = x_parent(k) + s_k · Σ_{i∈S_k} w'_i · (pos_i[k] − pos_i[parent(k)])`

  avec :
  - `S_k` : les parents membres ou porteurs de l'articulation k ;
  - `p_k = Σ_{i∈S_k} w'_i` : la présence ;
  - `s_k = curve(p_k) / p_k` : le facteur d'échelle.

  Cette formule rend à la fois le mélange, le rétrécissement des parties propres et l'accroche relative à l'attache. Pour deux parents, elle redonne `fuse` exactement.

**Tech Stack:** Python 3.12 (`.venv`), numpy, scipy, torch, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-11-03-chimeres-n-parents-design.md` (prolonge `2026-11-02-fusion-squelettes-design.md`)

## Global Constraints

- Toujours le Python de `.venv`. Modèle : `checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt`, configuration `configs/appendage_config.yaml`. Aucun entraînement.
- `data/axl/chimera*.py` n'importent que numpy et scipy.
- Les os d'appendice ne sont jamais retirés en silence. Les règles sont identiques pour tous les mélanges.
- La topologie de l'enfant ne dépend que de la liste ordonnée des parents, jamais des poids, de la graine ni de la dose.
- Avec deux parents et une dose de 0, le résultat est égal à `fuse(A, B, w)` à `1e-6` près (articulations, parents, présence).
- Un parent à 0 % ne contribue à aucune position, et ses parties propres ont une présence de 0.
- La dose de hasard par défaut vaut `DOSE = 0.8`. Les poids d'une partie valent `w'_i ∝ w_i · exp(dose · ε_i)`, renormalisés à une somme de 1, avec `ε_i` normal, fixé par (graine, partie, parent). Deux parties en miroir partagent leurs `ε`.
- Le code de forme mélange les codes de tous les parents selon les **poids globaux**, renormalisé : `‖z‖ = Σ w_i ‖z_i‖`.
- Le travail se fait sur la branche `feat/chimera-n-parents`, créée depuis `feat/bone-fields`. Les fichiers non suivis `.playwright-mcp/` et `bench/webgpu/sample_axl_v4.json` ne sont jamais ajoutés.
- Les textes destinés à l'utilisateur sont en français. Le code et les commentaires sont en anglais.

## Review Focus

1. **Un seul parent** (`N = 1`) : l'enfant est ce parent, à toutes les doses. → `test_fuse_n_single_parent` (tâche 3).
2. **Le même parent deux fois dans la liste** : l'enfant a la forme de ce parent, sans aucune partie en double. → `test_fuse_n_same_parent_twice` (tâche 3).
3. **Des poids qui ne somment pas à 1, ou tous nuls** : ils sont renormalisés ; s'ils sont tous nuls, un `ValueError` est levé. → `test_fuse_n_normalises_weights` (tâche 3).
4. **Un quatuor dont le squelette commun dépasse 200 articulations** : génération possible sur le GPU local et temps rapportés. → vérifié par le lancement de la tâche 4, chiffres dans le JSON.
5. **L'ordre des parents inversé** : pas de plantage, la topologie reste fixe pour cet ordre. → `test_fuse_n_other_order_still_consistent` (tâche 3).

---

### Task 1: `fuse` expose les rôles et les sources

**Files:**
- Modify: `data/axl/chimera.py` (`Child`, `_at`, `fuse`)
- Test: `tests/test_chimera.py`

**Interfaces:**
- Produces, ajoutés à `Child` :
  - `role_a, role_b : (K,) int8`, avec `ABSENT = 0`, `MEMBER = 1`, `CARRIER = 2` (constantes du module) :
    - matched : membre des deux côtés ;
    - chaîne virtuelle de A : A membre, B porteur ;
    - chaîne virtuelle de B : l'inverse ;
    - partie non appariée de A : A membre, B absent ;
    - partie non appariée de B : l'inverse.
  - `src_a, src_b : (K, 2) int64` et `frac_a, frac_b : (K,) float64`. La position du côté A est `(1−f)·A[src0] + f·A[src1]`.
    - Articulation exacte : `src0 = src1`, `f = 0`.
    - Côté porteur : la source de l'articulation parente de l'enfant.
    - Côté absent : `src = −1`.
- `_at_index(params, t) -> (k0, k1, f)` : indices dans la polyligne ; `_at` s'appuie dessus.

- [ ] **Step 1: Write the failing test** `test_fuse_exposes_roles_and_sources`. Sur `fuse(dog2(), bird2(), 0.3)` et `fuse(dog(), bird(), 0.8)` :
  - pour chaque côté non absent, la position reconstruite depuis `src`/`frac` vaut la position du parent utilisée par la fusion, vérifié à `w = 1` (côté A) et `w = 0` (côté B) contre `child.joints` à `1e-9` ;
  - `role_a[from_b] == ABSENT` et `role_b[from_a] == ABSENT` ;
  - les articulations des chaînes virtuelles de dog2 (origines 1 et 2) ont `role_b == CARRIER`.
- [ ] **Step 2: Run, expect FAIL** (`AttributeError: role_a`). Run: `.venv/Scripts/python -m pytest tests/test_chimera.py -q`
- [ ] **Step 3: Implement** the new fields.
- [ ] **Step 4: Run, expect PASS**, toute la suite de `tests/test_chimera.py` comprise.
- [ ] **Step 5: Commit.** Créer d'abord la branche : `git switch -c feat/chimera-n-parents`. Ajouter le spec et ce plan.
  `git commit -m "feat: chimera fusion exposes each child joint's role and source in both parents"`

---

### Task 2: Squelette commun à N parents

**Files:**
- Create: `data/axl/chimera_n.py`
- Test: `tests/test_chimera_n.py`

**Interfaces:**
- Consumes: `Skeleton`, `fuse`, `Child` with roles and sources, `ABSENT`/`MEMBER`/`CARRIER`.
- Produces:
  - `Union` (dataclass) :
    - `parents (K,)` ;
    - `reference (K,3)` : géométrie à poids égaux et sans rétrécissement, utilisée pour apparier le parent suivant ;
    - `appendage (K,) bool` ;
    - `pos (N,K,3)` : position de l'articulation dans la géométrie de chaque parent ;
    - `role (N,K) int8` ;
    - `origin (N,K) int64` : articulation du parent placée exactement ici, ou −1.
  - `union_skeleton(parents: list[Skeleton]) -> Union`.

**Algorithm (decided by the spec):**
- `U` démarre comme le parent 1 : membre partout, `pos[0] = joints`.
- Pour chaque parent suivant `P_i`, on calcule `child = fuse(Skeleton(U.reference, U.parents, U.appendage), P_i, w=(i−1)/i, presence_curve=lambda p: 1.0)`. Les nouvelles tables se déduisent ainsi :
  - pour chaque parent déjà fusionné `j` :
    - si `role_a` vaut membre, `pos_j = (1−f)·pos_j[src0] + f·pos_j[src1]` ; le rôle est porteur si `role_j[src0]` l'est, et membre sinon ;
    - si `role_a` vaut porteur, on recopie la position de l'articulation parente de l'enfant et le rôle devient porteur, sauf si `j` y est absent ;
    - si `role_a` vaut absent, le rôle est absent ;
    - `origin_j` est reporté pour les articulations exactes (`f = 0`, `src0 = src1`) ;
  - pour `P_i` : on reprend son rôle, sa source et son origine directement depuis `child` ;
  - `reference = child.joints`.

- [ ] **Step 1: Write the failing tests** (squelettes jouets `dog`, `bird`, `dog2`, `bird2` importés de `tests/test_chimera.py`)
  - `test_union_of_one_is_the_parent` : `union_skeleton([dog()])` a les parents et les positions du chien, avec `role == MEMBER` partout.
  - `test_union_of_two_matches_fuse` : la topologie de `union_skeleton([dog2(), bird2()])` est celle de `fuse(dog2(), bird2(), w)`, et ses tables `role`/`origin` égalent `role_a`/`role_b` et `origin_a`/`origin_b`.
  - `test_union_merges_parts_shared_by_later_parents` : un « insecte » jouet (`bird` avec les pattes retirées et des ailes identiques). Dans `union_skeleton([dog(), bird(), insect])`, les articulations d'aile de l'oiseau et de l'insecte sont les mêmes articulations du squelette commun, et l'aile de l'insecte n'est pas ajoutée une seconde fois.
  - `test_union_positions_at_the_parents` : pour chaque parent `i` et chaque articulation k avec `origin[i,k] >= 0`, on a `pos[i,k] == joints_i[origin[i,k]]`.
- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement** `Union` and `union_skeleton` as specified above.
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit** — `git commit -m "feat: common skeleton of N chimera parents, built parent by parent"`

---

### Task 3: Parties, poids tirés au hasard, `fuse_n`

**Files:**
- Modify: `data/axl/chimera_n.py`
- Test: `tests/test_chimera_n.py`

**Interfaces:**
- Consumes: tâche 2.
- Produces:
  - `parts_of(u: Union) -> tuple[np.ndarray, list]` : un identifiant de partie par articulation, et pour chaque partie l'identifiant de sa partie miroir (ou elle-même). Découpage du spec §3.2, sur `u.reference` :
    - corps = chemin de chaînes de la racine jusqu'à la tête ; la tête est la fin de chaîne, hors sol et hors appendice, de `x + y` maximal ;
    - partie « tête » = tout ce qui pend de la dernière chaîne du chemin ;
    - une partie par autre sous-arbre qui pend du chemin.

    Deux parties sont en miroir si elles ont la même articulation d'attache, si leurs `z` moyens sont de signes opposés, et si la distance entre le centre de l'une et le centre de l'autre retourné en Z est inférieure à `MIRROR_EPS = 0.1`.
  - `part_weights(w: np.ndarray, num_parts: int, mirror: list, seed: int, dose: float) -> np.ndarray (num_parts, N)` : la formule des Global Constraints. Le générateur est `np.random.default_rng(seed)` ; on tire `ε` de forme `(num_parts, N)` puis on recopie celui de la partie miroir de plus petit indice.
  - `ChildN` (dataclass) : `joints`, `parents`, `presence`, `origin (N,K)`, `parent_presence: list[np.ndarray]` (présence de chaque articulation de chaque parent dans l'enfant), `part (K,)`, `weights (num_parts, N)`.
  - `fuse_n(parents: list[Skeleton], w, seed: int = 0, dose: float = DOSE, presence_curve=lambda p: p, union: Union | None = None) -> ChildN`. Les poids sont renormalisés ; s'ils sont tous nuls, un `ValueError` est levé. `union` est réutilisable entre plusieurs appels, puisqu'il ne dépend pas des poids.
- **Géométrie :**
  - les articulations sont parcourues dans l'ordre de `u.parents` (les parents avant les enfants) ;
  - `p_k = Σ_{i∈S_k} w'_i[part(k)]`, avec `S_k` les membres et porteurs ;
  - `presence_k = curve(p_k)`, ou 0 si `p_k = 0` ;
  - `x_root = Σ_{i∈S} w'_i pos_i[root] / p_root` ;
  - `x_k = x_par + (curve(p_k)/p_k) · Σ_{i∈S_k} w'_i (pos_i[k] − pos_i[par])` ; si `p_k = 0`, on prend `x_k = x_par`.

- [ ] **Step 1: Write the failing tests**
  - `test_fuse_n_two_parents_without_chance_is_fuse` : pour `(dog(), bird())` et `(dog2(), bird2())`, et `w ∈ {0, 0.3, 0.8, 1}`, `fuse_n([a, b], [w, 1−w], dose=0)` égale `fuse(a, b, w)` (articulations à `1e-6`, parents, présence). Même chose avec `presence_curve=lambda p: p**2`.
  - `test_fuse_n_topology_ignores_weights_seed_and_dose` : sur `[dog(), bird(), dog2()]`, les parents sont identiques pour 3 jeux de poids, 3 graines et les doses 0 et 0.8.
  - `test_fuse_n_parent_at_zero_is_invisible` : avec `w = [0.5, 0.5, 0]`, les positions égalent `fuse_n([a, b], [.5, .5])` à graine et dose égales, sur les articulations qu'ils partagent (même origine), et toutes les articulations dont seul le 3ᵉ parent est membre ont une présence de 0.
  - `test_parts_keep_limbs_whole_and_mirror` :
    - pour `dog()` ajouté de 2 doigts sur la patte avant gauche, la patte et ses doigts ont le même identifiant de partie ;
    - le cou n'appartient pas à la partie tête, et les oreilles de `dog`, ajoutées au bout du cou, appartiennent à la partie tête ;
    - les pattes gauche et droite sont en miroir.
  - `test_part_weights` :
    - `dose=0` redonne `w` sur chaque ligne ;
    - un parent à 0 reste à 0 ;
    - deux parties en miroir ont des lignes égales ;
    - les poids sont continus en `w` (écart < 1e-2 pour un pas de 1e-3) ;
    - la même graine redonne les mêmes poids, et une autre graine des poids différents.
  - `test_fuse_n_single_parent`, `test_fuse_n_same_parent_twice`, `test_fuse_n_normalises_weights`, `test_fuse_n_other_order_still_consistent` : les cas du Review Focus 1, 2, 3 et 5. Pour le parent en double : l'enfant égale le parent pour tout `w` et pour la dose 0.8, et `K` est le nombre d'articulations du parent.
  - `test_fuse_n_random_trees` : 100 triplets d'arbres aléatoires (générateur de `tests/test_chimera.py`). On vérifie :
    - aucune exception, aucun NaN ;
    - une topologie constante sur 3 jeux de poids ;
    - à `w = e_i`, les articulations d'origine `i` sont exactement à la place de celles du parent `i`.
- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement** `parts_of`, `part_weights`, `ChildN`, `fuse_n`.
- [ ] **Step 4: Run, expect PASS**, puis la suite complète : `.venv/Scripts/python -m pytest -q`
- [ ] **Step 5: Commit** — `git commit -m "feat: N-parent chimera fusion with per-part weights drawn at random (mirror parts share their draw)"`

---

### Task 4: Mode aléatoire, planches et mesures

**Files:**
- Create: `scripts/chimera_n_plates.py`
- Test: `tests/test_chimera_n_plates.py`

**Interfaces:**
- Consumes:
  - `fuse_n` et `union_skeleton` ;
  - depuis `scripts/chimera_plates.py` : `skeleton_of`, `faded_cloud`, `generate_child`, `continuity`, `_side_view`, `COUPLES` (les UUID connus).
- Produces:
  - `Recipe` (dataclass) : `uuids: list[str]`, `labels: list[str]`, `weights: list[float]`, `seed: int`, `dose: float` ; `str(recipe)` donne une ligne rejouable.
  - `blend_codes_n(codes: list[Tensor], w) -> Tensor` : mélange renormalisé ; avec deux codes, il égale `blend_codes`.
  - `perceived_shares(gen, parent_gens: list[Tensor]) -> np.ndarray` : `p_i ∝ 1/d_i`, normalisé, avec `d_i` la distance de Chamfer (`chamfer` de `parts_plates`) ; si un `d_i` est nul, ce parent reçoit 1.
  - `random_recipe(ds, rng) -> Recipe` : 2, 3 ou 4 parents (même probabilité), distincts, au plus un humanoïde (`ds.groups`), poids Dirichlet(1…1), graine `rng.integers(2**31)`, `dose = DOSE`.
  - `child_cloud(fm, ds, recipe, num_points, union=None) -> tuple[Tensor, ChildN]` : `fuse_n`, puis les codes de chaque parent lus par `faded_cloud` avec `child.parent_presence[i]`, mélangés par `blend_codes_n` avec les poids globaux ; génération avec `seed = recipe.seed`.

- [ ] **Step 1: Write the failing tests**
  - `test_blend_codes_n_matches_two_parent_blend` ;
  - `test_perceived_shares` : un enfant égal au parent 2 donne la part 1 au parent 2 ; les parts somment à 1 ;
  - `test_random_recipe_rules` : sur 200 tirages avec un faux `ds` (`groups` = 70 % animal et 30 % humanoïde, `uuids`), on vérifie 2 à 4 parents distincts, au plus un humanoïde, des poids positifs de somme 1, et que la même graine de `rng` redonne la même recette.
- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Implement.** `main()` :
  - `MIXES` (mélanges choisis, UUID et noms tirés de `COUPLES` et des planches de candidats) :
    - chien + oiseau + abeille ;
    - girafe + poisson + crocodile ;
    - loup + fée ailée + éléphant + rat.
  - Planche `docs/axl/chimera_n.png` : une ligne par mélange (avec des poids égaux par défaut) ; colonnes : chaque parent sur son vrai squelette, 4 tirages (graines 0 à 3, `DOSE`), puis un tirage à dose 0.
  - Planche `docs/axl/chimera_random.png` : 8 recettes de `random_recipe(rng = default_rng(2026))`, une vignette par parent puis l'enfant, avec la recette en titre.
  - `docs/axl/chimera_n.json` :
    - pour chaque mélange : le nombre d'articulations (de chaque parent et de l'enfant), les parts perçues de chaque tirage et leur écart, la continuité (à graine 0, les poids des deux premiers parents s'échangent linéairement par pas de 0.1, les autres restent fixes), les temps de fusion et de génération ;
    - un exemple avec l'ordre des parents inversé (premier mélange) ;
    - sur 30 recettes aléatoires : les parts perçues et la corrélation de Pearson entre poids globaux et parts, tous parents confondus ;
    - la plus grande taille de squelette commun rencontrée, et le temps correspondant.
- [ ] **Step 4: Run tests, expect PASS** ; puis lancer `.venv/Scripts/python scripts/chimera_n_plates.py > .superpowers/sdd/2026-11-03-chimera-n/run.log` en arrière-plan. Résultat attendu : les deux planches et le JSON existent, et le résumé imprimé donne pour chaque mélange les parts, la continuité et les temps.
- [ ] **Step 5: Regarder les planches.** Si les tirages à `DOSE = 0.8` sont trop sages ou trop chaotiques, ajuster `DOSE` une seule fois, pour tous les mélanges, relancer, puis le consigner.
- [ ] **Step 6: Commit** — `git add scripts/chimera_n_plates.py tests/test_chimera_n_plates.py docs/axl/chimera_n.png docs/axl/chimera_random.png docs/axl/chimera_n.json && git commit -m "feat: N-parent chimera plates, random recipes and measures"`

---

### Task 5: Compte rendu

**Files:**
- Modify: `docs/resultats.md` (nouvelle section à la fin)

- [ ] **Step 1: Écrire la section « Chimères à plusieurs parents »** :
  - le protocole ;
  - le tableau par mélange : parts perçues moyennes, leur écart d'un tirage à l'autre, continuité, taille du squelette, temps ;
  - la corrélation entre poids et parts sur les 30 recettes aléatoires ;
  - l'effet de l'ordre des parents ;
  - la lecture des planches face aux anti-buts du spec (membre coupé, ailes de tailles différentes, parent à 0 % visible, aspect hérissé) ;
  - les deux planches.

  Les chiffres viennent uniquement de `docs/axl/chimera_n.json`.
- [ ] **Step 2: Lancer la suite complète** : `.venv/Scripts/python -m pytest -q`. Résultat attendu : tous les tests passent.
- [ ] **Step 3: Commit** — `git commit -am "docs: N-parent chimera results"`
