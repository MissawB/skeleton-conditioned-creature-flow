# Champs par os : plan du premier test

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**But :** construire un auto-encodeur de champs d'occupation attachés aux os, l'entraîner sur un sous-ensemble d'Articulation-XL, et décider, sur les critères du §5 de la spec, si la piste mérite sa partie générative.

**Architecture :**
- Un cache séparé (`data/cache/axl_fields`) relit les maillages et stocke, pour chaque créature : des points de surface (tirage uniforme et arêtes vives) et des points de requête étiquetés dedans/dehors. L'étiquette vient du nombre d'enroulement généralisé, avec un épaississement des feuilles.
- Le modèle `BoneFieldAE` encode les points de surface de chaque articulation, dans son repère local, en un code. Un décodeur partagé donne un logit d'occupation par articulation.
- Les logits des articulations proches d'une requête sont combinés par un max doux (log-somme-exp à température).
- L'évaluation extrait un maillage par marching cubes, tire 8192 points de sa surface et les note avec les mesures existantes. Elle fait de même avec l'occupation exacte, qui sert de plafond.

**Stack :** PyTorch (.venv, CUDA), numpy, scipy, `libigl==2.6.3` (nombre d'enroulement rapide, distance au maillage) et `scikit-image==0.26.0` (marching cubes), deux nouvelles dépendances épinglées dans `requirements.txt`.

**Spec :** `docs/superpowers/specs/2026-10-30-champs-par-os-design.md`

## Global Constraints

- Uniquement `.venv/Scripts/python.exe` ; le Python système n'est jamais utilisé ni modifié. Pas de contournement SSL.
- Un seul job GPU local à la fois. Kaggle (T4, fp16, 690 min par session) seulement si le local ne suffit pas, et chaque envoi est annoncé à l'utilisateur avec sa taille avant d'être fait.
- Les créatures gardent la normalisation et l'orientation du cache principal (`data/cache/axl`), qui n'est pas modifié. L'annexe des os d'appendice (`<split>_appendages.npz`) donne les os étendus.
- **Épaississement :** est « dedans » un point dont |nombre d'enroulement| > 0.5 **ou** qui est à moins de τ de la surface, avec τ entre 0.005 et 0.01 (valeur retenue consignée).
- **Pas de code global :** chaque articulation n'a que son code (la spec, choix 2).
- **Budget de réglage :** 3 à 4 essais, choisis sur le jeu de validation (`select_creatures(ds, 60, 1, exclude=eval)`). Le jeu d'évaluation (`select_creatures(ds, 60, 0)`) n'est noté qu'une fois, sur l'essai retenu.
- **Critères (spec §5), tous requis :**
  - `out>0.02` < 25 % ;
  - perdus en tout < 18 %, ou, si le plafond dépasse 13 %, ≤ plafond + 5 points et < 29.0 % ;
  - perdus loin ≤ 26.1 % ;
  - les trois contrôles visuels (deux antennes séparées ; jambes séparées et coins du robot à moins de 0.04 ; aucune couture).
- **Mode de calcul des taux :**
  - `out>0.02` se lit comme la médiane par créature affichée par `score`. Le 65 % de la spec est cette médiane (0.6531).
  - Les taux de parties perdues sont calculés sur tous les points ensemble (`lost_pooled`).
- **Références :** `data/cache/haze/kaggle058_eval_8192.npz` et `kaggle058_val_8192.npz` (`appendage_v1`). Mesures : `haze_stats` (`scripts/measure_haze.py`), `lost_stats` et `pooled_lost` (`pipeline/creature_eval.py`, `scripts/measure_haze.py`).

## Review Focus

- **Os de longueur nulle** (articulation confondue avec son enfant ou son parent) : le repère local reste défini (axe de repli), sans NaN. Test : Task 3, `test_bone_frames_handle_zero_length`.
- **Requête loin de tout os** : le logit combiné est fini et négatif (dehors) ; jamais un log-somme-exp sur des -inf. Test : Task 3, `test_far_query_is_outside_and_finite`.
- **Articulation sans point de surface** (racine, os interne) : elle reçoit un code « vide » appris, et le champ reste fini. Test : Task 3, `test_joint_without_points_gets_empty_code`.
- **Maillage aux faces retournées ou dupliquées** : l'occupation d'une boîte fermée reste juste grâce à |w| > 0.5. Test : Task 1, `test_occupancy_ignores_face_orientation`.
- **Champ sans surface sur la grille** (tout dehors, ou tout dedans) : l'évaluation note la créature comme entièrement perdue, au lieu de planter. Test : Task 5, `test_empty_field_scores_as_lost`.

---

### Task 1 : occupation et arêtes vives

**Files :**
- Create : `data/axl/occupancy.py`
- Modify : `requirements.txt` (`libigl==2.6.3`, `scikit-image==0.26.0`)
- Test : `tests/test_occupancy.py`

**Interfaces :**
- Produces :
  - `occupancy(query (Q,3) float, vertices (V,3), faces (F,3) int, thickness: float) -> (Q,) bool` : |nombre d'enroulement généralisé| > 0.5, ou distance non signée au maillage < `thickness`.
  - `sharp_edge_points(vertices, faces, num_points: int, rng, angle_deg: float = 30.0) -> (n,3) float` : points tirés uniformément le long des arêtes dont l'angle dièdre dépasse `angle_deg`, et des arêtes de bord. Renvoie `(0,3)` si aucune arête n'est vive.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_closed_box_inside_outside():
    v, f = _box(half=0.5)                       # helper: 8 vertices, 12 triangles, outward faces
    q = np.array([[0, 0, 0], [0.45, 0, 0], [0.6, 0, 0], [2, 2, 2]], float)
    assert occupancy(q, v, f, thickness=0.0).tolist() == [True, True, False, False]

def test_occupancy_ignores_face_orientation():
    v, f = _box(half=0.5)
    f = f.copy(); f[::2] = f[::2, ::-1]          # half the faces flipped
    f = np.concatenate([f, f[:3]])               # and a few duplicated
    q = np.array([[0, 0, 0], [0.6, 0, 0]], float)
    assert occupancy(q, v, f, thickness=0.0).tolist() == [True, False]

def test_open_sheet_is_thickened():
    v = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float); f = np.array([[0, 1, 2], [0, 2, 3]])
    q = np.array([[0, 0, 0.004], [0, 0, -0.004], [0, 0, 0.02]], float)
    assert occupancy(q, v, f, thickness=0.008).tolist() == [True, True, False]

def test_sharp_edges_lie_on_box_edges():
    v, f = _box(half=0.5)
    p = sharp_edge_points(v, f, 500, np.random.default_rng(0))
    assert len(p) == 500
    assert np.allclose(np.sort(np.abs(p), axis=1)[:, 1:], 0.5, atol=1e-6)   # two coordinates at +-0.5: on an edge

def test_smooth_mesh_has_no_sharp_edges():
    v, f = _icosphere(subdivisions=3)            # helper: a fine sphere, dihedral angles well under 30 degrees
    assert sharp_edge_points(v, f, 100, np.random.default_rng(0)).shape == (0, 3)
```

- [ ] **Step 2 : vérifier qu'ils échouent.** `.venv/Scripts/python.exe -m pytest tests/test_occupancy.py -q`. Attendu : ImportError sur `data.axl.occupancy`.
- [ ] **Step 3 : installer les deux dépendances dans `.venv`, les épingler, puis implémenter.** Utiliser `igl.fast_winding_number_for_meshes` (repli sur `igl.winding_number` si l'API de la version diffère) et `igl.point_mesh_squared_distance`. Les arêtes vives se calculent sur la table des arêtes partagées par deux faces, à partir de l'angle entre leurs normales.
- [ ] **Step 4 : vérifier.** Les 5 tests passent, puis toute la suite (`-m pytest -q`).
- [ ] **Step 5 : commit** : `feat: mesh occupancy by generalized winding number with sheet thickening, and sharp-edge sampling`

---

### Task 2 : cache des champs

**Files :**
- Create : `data/axl/build_fields.py`, `scripts/build_fields.py`
- Modify : `data/axl/dataset.py` (méthode `owners`)
- Test : `tests/test_build_fields.py`

**Interfaces :**
- Consumes : `occupancy`, `sharp_edge_points` (Task 1) ; `_read_row_group`, `TABLE_COLUMNS` (`data/axl/build.py`) ; le repère du cache principal, calculé comme `process_head` le fait (`canonical_rotation`, `head_frame`, `scale`).
- Produces :
  - `process_fields(row: dict, cached: dict, rng, num_surface=16384, num_edge=4096, num_near=32768, num_volume=8192, thickness=0.008) -> dict` : les clés `uuid`, `surface` (num_surface,3) f16, `edge` (≤ num_edge,3) f16, `query` (num_near + num_volume,3) f16, `occ` (bool). Lève `ValueError(raison)` pour rejeter une créature.
    - Les requêtes proches sont des points de surface (uniformes et arêtes, moitié-moitié) décalés par un bruit gaussien d'écart-type 0.005 pour une moitié, 0.02 pour l'autre.
    - Les requêtes de volume sont uniformes dans la boîte des articulations et de la surface, élargie de 0.1.
  - `build_field_row_group(split, index, cache_dir, out_dir, uuids: set, open_fn=open_parquet, seed=0) -> (kept, rejected)` : écrit `<out_dir>/<split>/rgNNNN.npz` (clés `uuids`, `surface`, `edge`, `query`, `occ`, et leurs `*_offsets`) et `rgNNNN.rejects.json`, par fichier temporaire puis renommage, comme `build_head_row_group`.
  - `select_field_creatures(cache_dir) -> dict[str, set]` :
    - **train** : toutes les créatures des premiers fragments du train, dans l'ordre, jusqu'à au moins 2 000 créatures ;
    - **test** : les 60 créatures d'évaluation et les 60 de validation de `measure_haze`.
  - `AXLDataset.owners(i: int) -> (N,) int64` : articulation dominante (poids de peau maximal) de chaque point dense du cache, remplacée par l'os d'appendice propriétaire quand l'annexe le dit (`point_joint`).
  - CLI : `scripts/build_fields.py --workers 8` construit les deux splits ; un fragment déjà écrit est sauté.

- [ ] **Step 1 : écrire les tests qui échouent.** Ils reprennent la fixture de `tests/test_appendage_annex.py::_cache` (bâton et antenne oubliée par le rig), avec son miroir :

```python
def test_fields_are_in_the_main_cache_frame(tmp_path):
    # surface points of the field cache lie on the main cache cloud (same normalisation and orientation)
    entry = _built(tmp_path)["antenna"]
    dense = AXLDataset(cache, "train", augment=False).deformed(i, rng, augment=False)["points"]
    assert np.median(cKDTree(dense).query(entry["surface"].astype(np.float32))[0]) < 0.01

def test_query_labels_match_the_mesh(tmp_path):
    entry = _built(tmp_path)["antenna"]
    occ, q = entry["occ"], entry["query"].astype(np.float32)
    assert 0.02 < occ.mean() < 0.6                       # both labels present near the thin prisms
    far = cKDTree(entry["surface"].astype(np.float32)).query(q)[0] > 0.05
    assert not occ[far].any()                             # nothing is inside far from a 0.03-radius prism

def test_owners_follow_the_annex(tmp_path):
    ds = AXLDataset(cache, "train", augment=False, appendages=True)
    raw = ds.deformed(i, rng, augment=False)
    own = ds.owners(i)
    assert len(own) == len(raw["points"]) and (own[raw["appendage"]] >= 2).all()   # antenna points owned by added joints

def test_selection_takes_whole_shards_and_the_test_creatures(tmp_path):
    sel = select_field_creatures(cache)
    assert sel["train"] == set(AXLDataset(cache, "train").uuids)    # the toy cache has fewer than 2000 creatures
```

- [ ] **Step 2 : vérifier qu'ils échouent** (ImportError).
- [ ] **Step 3 : implémenter.** Les créatures dont `occupancy` ou le tirage échoue sont rejetées, avec leur raison, dans `rejects.json`.
- [ ] **Step 4 : vérifier.** Les tests passent, puis toute la suite.
- [ ] **Step 5 : construire le vrai cache.** `.venv/Scripts/python.exe scripts/build_fields.py --workers 8`, en arrière-plan. Consigner dans le registre : la durée, la taille sur disque, le nombre de créatures gardées et rejetées par split, avec les trois raisons les plus fréquentes, et la part de requêtes « dedans ». Attendu : au moins 1 900 créatures d'entraînement et les 120 de test, sinon une décision consignée.
- [ ] **Step 6 : commit** : `feat: per-creature occupancy cache read from the meshes (sharp edges, thickened sheets), in the main cache frame`

---

### Task 3 : modèle `BoneFieldAE`

**Files :**
- Create : `models/bone_fields.py`
- Test : `tests/test_bone_fields.py`

**Interfaces :**
- Produces :
  - `joint_frames(joints (B,J,3), parents (B,J), joint_mask (B,J)) -> (origin (B,J,3), rotation (B,J,3,3), scale (B,J))` : origine à l'articulation ; axe x vers la moyenne de ses enfants, ou depuis son parent pour une feuille ; axe de repli (0,1,0) si cette direction est nulle ; `scale` = distance moyenne aux enfants (ou au parent), bornée en bas à 0.05. Le reste du repère est orthonormé et déterministe.
  - `class BoneFieldAE(nn.Module)` : `__init__(code_dim=64, hidden=128, enc_layers=3, dec_layers=4, fourier=6, k_nearest=8, temperature=0.05)`.
    - `encode(surface (B,N,3), owners (B,N) long, joints, parents, joint_mask) -> codes (B,J,C)`. PointNet partagé sur les points de chaque articulation, exprimés dans son repère et divisés par `scale`, puis max-pool. Une articulation sans point reçoit `self.empty_code` (paramètre appris).
    - `decode(codes, joints, parents, joint_mask, query (B,Q,3)) -> logits (B,Q)`. Pour chaque requête, on prend les `k_nearest` articulations valides dont le segment vers ses enfants est le plus proche. Le MLP reçoit la requête locale (avec des features de Fourier à `fourier` fréquences), le code, et la distance au segment. Les logits sont combinés par `temperature * logsumexp(logit_j / temperature)`.
    - `forward(surface, owners, joints, parents, joint_mask, query) -> logits` = `decode(encode(...), ...)`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_bone_frames_handle_zero_length():
    joints = torch.tensor([[[0., 0, 0], [0., 0, 0], [0., 1, 0]]]); parents = torch.tensor([[-1, 0, 1]])
    o, R, s = joint_frames(joints, parents, torch.ones(1, 3, dtype=torch.bool))
    assert torch.isfinite(R).all() and torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand(1, 3, 3, 3), atol=1e-5)
    assert (s >= 0.05).all()

def test_far_query_is_outside_and_finite():
    m = BoneFieldAE(); out = m(*_toy_batch(), query=torch.tensor([[[50., 50, 50]]]))
    assert torch.isfinite(out).all() and (out < 0).all()      # far from every segment: decoder sees a large distance

def test_joint_without_points_gets_empty_code():
    surface, owners, j, p, mask = _toy_batch(); owners[:] = 1   # every point on joint 1, none on 0 and 2
    codes = BoneFieldAE().encode(surface, owners, j, p, mask)
    assert torch.equal(codes[0, 0], codes[0, 2]) and torch.isfinite(codes).all()

def test_padded_joints_are_ignored():
    # same creature with 3 extra padded joints (mask False, parents -2): identical logits
    assert torch.allclose(m(*plain, query=q), m(*padded, query=q), atol=1e-5)

def test_overfits_two_parallel_sticks():
    # two thin parallel sticks 0.06 apart, each on its own joint: after 400 Adam steps (lr 1e-3, CPU),
    # the midpoint between them is outside and both stick centres are inside
    assert logit(mid) < 0 and logit(c1) > 0 and logit(c2) > 0
```

`test_far_query_is_outside_and_finite` exige un biais négatif loin des os. Le décodeur reçoit la distance au segment ; on ajoute à la sortie un terme fixe `-softplus(distance - 0.1) * 50`, pour qu'aucune articulation lointaine ne puisse dire « dedans ».

- [ ] **Step 2 : vérifier qu'ils échouent** (ImportError).
- [ ] **Step 3 : implémenter.**
- [ ] **Step 4 : vérifier.** Les 5 tests passent, puis toute la suite.
- [ ] **Step 5 : commit** : `feat: per-joint occupancy field auto-encoder (local frames, shared decoder, soft max over nearest joints)`

---

### Task 4 : données et entraînement

**Files :**
- Create : `data/axl/fields_dataset.py`, `scripts/train_fields.py`, `configs/fields_config.yaml`
- Test : `tests/test_train_fields.py`

**Interfaces :**
- Consumes : le cache de la Task 2, `AXLDataset(..., appendages=True)` et `owners`, `BoneFieldAE` (Task 3).
- Produces :
  - `class FieldDataset(Dataset)`, `__init__(fields_dir, cache_dir, split, num_surface=4096, edge_share=0.25, num_query=8192, near_share=0.8, max_joints=None)`.
    - `__getitem__` renvoie `surface` (num_surface,3) : uniforme, plus `edge_share` de points d'arête.
    - Il renvoie aussi `owners` : propriétaire du point dense du cache principal le plus proche, via `AXLDataset.owners`.
    - Il renvoie enfin `query` (num_query,3) et `occ` : `near_share` de requêtes proches, le reste en volume.
    - Plus `joints`, `parents` (rig étendu), `uuid` et `group`.
    - Les tenseurs sont au format de `collate_skeletons` pour le bourrage des articulations. Pas d'augmentation de pose dans ce test.
    - Les créatures sans entrée dans le cache des champs sont ignorées.
  - `scripts/train_fields.py --config --max-minutes --checkpoint-dir --resume`. Boucle AdamW, BCE sur les logits, autocast bf16 en local, tirage 70/30 (`sampling_weights`). Un checkpoint par époque, avec le modèle, l'optimiseur et l'époque ; à l'arrêt par budget, le dernier état est sauvé.
  - Une perte de validation (BCE et précision des étiquettes sur les créatures de validation) est affichée à chaque époque.
  - `configs/fields_config.yaml` : chemins des caches, hyperparamètres du modèle de la Task 3, `batch_size`, `learning_rate`, `num_epochs`, `thickness`, `checkpoint_dir: checkpoints/fields_trial1`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_dataset_item_shapes_and_owner_range(tmp_path):
    item = FieldDataset(fields, cache, "train", num_surface=256, num_query=512)[0]
    assert item["surface"].shape == (256, 3) and item["query"].shape == (512, 3) and item["occ"].dtype == torch.bool
    assert item["owners"].min() >= 0 and item["owners"].max() < len(item["joints"])

def test_train_fields_budget_stops_and_saves(tmp_path, monkeypatch):
    # toy cache, tiny model, --max-minutes 0.0001: exactly one epoch runs and model_epoch_001.pt exists
    assert os.listdir(tmp_path / "ckpt") == ["model_epoch_001.pt"]

def test_train_fields_resumes(tmp_path, monkeypatch):
    # 1 epoch, then --resume with num_epochs 2: model_epoch_002.pt exists and training restarted at epoch 2
```

- [ ] **Step 2 : vérifier qu'ils échouent.**
- [ ] **Step 3 : implémenter.**
- [ ] **Step 4 : vérifier.** Les tests passent, puis toute la suite. Lancer un essai réel de 5 minutes et consigner : le débit (créatures/s), la mémoire GPU, et la BCE qui baisse.
- [ ] **Step 5 : commit** : `feat: field dataset and training script for the per-joint auto-encoder`

---

### Task 5 : évaluation, plafond et planche

**Files :**
- Create : `scripts/eval_fields.py`
- Test : `tests/test_eval_fields.py`

**Interfaces :**
- Consumes : `BoneFieldAE`, `FieldDataset`, `occupancy` ; `haze_stats` (`scripts/measure_haze.py`), `lost_stats` (`pipeline/creature_eval.py`), `pooled_lost` ; les fichiers `kaggle058_{eval,val}_8192.npz`, dont le tableau `real` sert de nuage réel et de référence.
- Produces :
  - `field_surface(logit_fn, joints, parents, resolution: int, num_points=8192, rng) -> (8192,3) or None` :
    - On évalue `logit_fn` sur une grille couvrant la boîte du squelette élargie de 0.15. Seuls les voxels à moins de 0.3 d'un segment sont calculés, les autres valent « dehors ».
    - Marching cubes au niveau 0, puis 8192 points tirés à proportion de l'aire des triangles.
    - Renvoie `None` si la grille n'a aucune surface.
  - `corner_distances(gen (N,3), real (M,3), head_min_y=0.42) -> (8,)` : distance du point généré le plus proche à chacun des 8 sommets de la boîte englobante des points réels au-dessus de `head_min_y`.
  - CLI `--checkpoint --config --set {eval,val} --resolution 256 --out <npz> --plate <png>`. Pour chaque créature, deux surfaces sont produites et notées :
    - le modèle ;
    - le **plafond**, c'est-à-dire l'occupation exacte de la Task 1 sur la même grille, via le maillage relu.
  - Résultats affichés :
    - `haze_stats` en médiane, `lost` et `lost_pooled`, pour le modèle, le plafond et `appendage_v1` (relu depuis le npz) ;
    - les distances aux coins du robot `6dfebcc9` (seulement s'il fait partie du jeu) ;
    - un verdict ligne par ligne contre les critères chiffrés.
  - Planche : le réel, `appendage_v1`, le modèle et le plafond, en vues de face et de profil. Toujours l'insecte `4d4e06ae` et le robot `6dfebcc9`, plus 6 autres créatures du jeu.
  - Une surface `None` compte comme une créature entièrement perdue (`lost` = 1, `out>0.02` = 1).

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_field_surface_of_a_sphere():
    pts = field_surface(lambda q: 0.3 - q.norm(dim=-1), *_one_joint(), resolution=64, rng=np.random.default_rng(0))
    r = np.linalg.norm(pts, axis=1)
    assert pts.shape == (8192, 3) and abs(np.median(r) - 0.3) < 0.01

def test_empty_field_scores_as_lost():
    assert field_surface(lambda q: -torch.ones(q.shape[:-1]), *_one_joint(), resolution=32, rng=rng) is None
    row = score_creature(None, real, joints, parents)     # helper used by the CLI
    assert row["lost"] == 1.0 and row["out>0.02"] == 1.0

def test_corner_distances_on_a_cube():
    real = _cube_surface(half=0.2, centre=(0, 0.6, 0)); gen = real.copy()
    assert np.allclose(corner_distances(gen, real), 0, atol=0.02)
    rounded = gen * 0.9 + np.array([0, 0.06, 0])           # shrunk cube: corners pulled inwards
    assert (corner_distances(rounded, real) > 0.03).all()
```

- [ ] **Step 2 : vérifier qu'ils échouent.**
- [ ] **Step 3 : implémenter.** La grille est évaluée par lots sur le GPU.
- [ ] **Step 4 : vérifier.** Les tests passent, puis toute la suite.
- [ ] **Step 5 : plafond seul.** Lancer sur `--set val` sans checkpoint (option `--ceiling-only`) et consigner le plafond (`out>0.02`, `lost_pooled`). Si le plafond lui-même rate `out>0.02` < 25 % ou les coins du robot, **s'arrêter et le dire à l'utilisateur** : c'est alors la résolution, l'épaississement ou les données qui sont en cause, pas le modèle.
- [ ] **Step 6 : commit** : `feat: field evaluation (marching cubes surface, ceiling from exact occupancy, robot corners, plate)`

---

### Task 6 : essais, décision et rapport

**Files :**
- Create : `configs/fields_trial{2,3,4}.yaml` (selon les besoins), `docs/axl/plate_fields_*.png`
- Modify : `docs/resultats.md` (nouvelle section)

- [ ] **Step 1 : essai 1** avec `configs/fields_config.yaml`, `--max-minutes 120`, puis `eval_fields.py --set val`. Consigner les chiffres face aux critères et au plafond.
- [ ] **Step 2 : essais 2 à 4, seulement si nécessaire.** Chaque essai change une seule chose, choisie d'après le précédent et consignée en Ruling :
  - la taille du décodeur ou du code (si le champ est trop lisse) ;
  - `temperature` ou `k_nearest` (si des coutures ou des fusions apparaissent) ;
  - la part de points d'arête ou de requêtes proches (si les coins sont arrondis).
  On s'arrête dès qu'un essai atteint tous les critères chiffrés sur la validation.
- [ ] **Step 3 : évaluation unique** de l'essai retenu (le meilleur sur la validation) avec `--set eval`, et sa planche `docs/axl/plate_fields_eval.png`.
- [ ] **Step 4 : rapport.** Une section de `docs/resultats.md` avec :
  - le tableau du modèle, du plafond et d'`appendage_v1` sur l'évaluation et la validation ;
  - les coins du robot ;
  - les essais et leurs chiffres ;
  - les heures de calcul ;
  - la planche.
  Mettre à jour la mémoire (`creatures-all-species.md`). Commit : `docs: per-joint field first test results`.
- [ ] **Step 5 : s'arrêter et montrer la planche à l'utilisateur.** Il juge les trois contrôles visuels et décide : partie générative ou arrêt.
