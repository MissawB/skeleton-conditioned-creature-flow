# Des os pour les appendices : plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** : ajouter au rig de chaque créature des branches qui suivent ses appendices (régions à plus de 0.25 du squelette). On les stocke dans un fichier annexe au cache, puis on entraîne l'architecture `axl_v4` sur ces rigs étendus, avec un sur-tirage des appendices, pendant un essai de 2 h contre `base_2h`.

**Architecture** :
- `data/axl/appendages.py` découpe les points loin du rig en régions connexes (graphe kNN). Pour chacune, il trace un axe par niveaux de distance géodésique depuis la racine, en scindant aux embranchements, et le rattache à l'articulation existante la plus proche.
- Un script écrit l'annexe par split.
- `AXLDataset(appendages=..., oversample=...)` l'applique à la lecture :
  - articulations ajoutées ;
  - peau des points d'appendice remplacée par un poids 1 sur l'articulation de début de leur segment (« une articulation possède le segment vers ses enfants », comme dans `tests/axl_fixtures.py`) ;
  - surface des points d'appendice multipliée par `oversample` dans `resample`.
- Mesures, génération et planches prennent l'option.

**Tech Stack** : NumPy, SciPy (`scipy.spatial.cKDTree`, `scipy.sparse.csgraph`), PyTorch 2.11, scripts existants.

**Spec** : `docs/superpowers/specs/2026-10-28-os-appendices-design.md` (avec `2026-10-27-modele-corps-parties-design.md`).

## Global Constraints

- `.venv\Scripts\python.exe` uniquement. Pur NumPy, SciPy et PyTorch, sans extension compilée.
- Le cache `data/cache/axl` et `axl_v4` restent intacts. L'annexe tient en **quelques centaines de Mo au plus**, et le traitement en **quelques heures CPU**.
- Seules les régions à plus de **r = 0.25** du rig existant reçoivent des os. Une branche ne relie que des points connexes d'une même région.
- **Contrôle des os**, sur tous les points des 60 créatures d'évaluation et des 60 de validation :
  - cible : part des points à plus de 0.25 du squelette **étendu** sous **5 %** ;
  - au-delà de **10 %** : **STOP** et rapport ;
  - les anti-buts (os parasites, os à travers le vide) l'emportent sur la cible.
- Le code z se calcule à l'évaluation sur un nuage tiré avec le même sur-tirage. Les mesures restent faites contre le nuage réel uniforme. « Perdus loin » se mesure par rapport au **squelette d'origine**.
- **Passage de l'essai** :
  - points perdus loin : au moins 10 points de mieux que `base_2h`, **sur l'évaluation (57.2 %) et sur la validation (51.8 %)** ;
  - sensibilité ≥ **0.19**, mesurée sur les rigs étendus ;
  - générés à plus de 0.05 : au plus **40.8 %** ;
  - planches jugées par l'utilisateur.
- Un seul job GPU local ; accord avant Kaggle, merge ou suppression de checkpoint ; la suite `pytest` reste verte.

## Review Focus

- **Créature sans région lointaine.** Son rig doit rester exactement le même, sans os ni réaffectation de peau. Test : Task 1, `test_no_far_region_adds_nothing`.
- **Deux régions séparées.** Aucun os ne doit les relier. Test : Task 1, `test_separate_regions_get_separate_branches`.
- **Augmentation avec une articulation ajoutée absente** (`presence` 0, la partie retirée). Pas d'erreur, et les points de la branche sont masqués. Test : Task 2, `test_augmentation_with_appendage_bones`.
- **Annexe absente ou désaccordée** (uuids différents). `AXLDataset` doit lever une erreur claire, et non appliquer de mauvais os. Test : Task 2, `test_annex_must_match_the_split`.
- **Rig étendu à beaucoup d'articulations** (au-delà de `checkpoint_above_joints = 128`). Le nombre d'os ajoutés est plafonné par créature, à une valeur consignée. Test : Task 1, `test_bones_per_creature_are_capped`.

---

### Task 1 : extraction des branches d'appendice

**Files :**
- Create : `data/axl/appendages.py`
- Test : `tests/test_appendages.py`

**Interfaces :**
- Produces : `extend_rig(points: np.ndarray (P,3), joints (J,3), parents (J,), reach: float = 0.25, link: float = 0.04, step: float = 0.06, min_points: int = 30, max_bones: int = 48) -> dict`. Le dict contient :
  - `joints` (J+M, 3) et `parents` (J+M,) : l'original, suivi des M articulations ajoutées, dont les parents pointent vers l'original ou vers des ajoutées ;
  - `point_joint` (P,) int : l'articulation qui possède le point, ou -1 si sa peau est inchangée ;
  - `added` (int).

  Algorithme, avec la distance de `pipeline.creature_eval.distance_to_skeleton` :
  1. les points à plus de `reach` du rig forment des régions, qui sont les composantes connexes du graphe des voisins à moins de `link` ;
  2. les régions de moins de `min_points` points sont ignorées ;
  3. la racine de chaque région est son point le plus proche du rig, rattaché à l'articulation existante la plus proche ;
  4. on calcule la distance géodésique depuis la racine (Dijkstra sur le graphe) ;
  5. on découpe en niveaux de largeur `step`, puis chaque niveau en sous-composantes connexes. Chaque sous-composante donne une articulation à son centroïde. Son parent est la sous-composante du niveau précédent à laquelle elle est reliée, ou l'articulation de rattachement au niveau 0 ;
  6. chaque point appartient à l'articulation **parente** de sa sous-composante, c'est-à-dire au segment qui y mène ;
  7. par créature, au plus `max_bones` ajouts : on garde d'abord les régions les plus grandes ;
  8. le résultat est déterministe.

- [ ] **Step 1 : tests qui échouent**

```python
def stick_with_antenna():
    joints = np.array([[0., 0, 0], [0., 0.5, 0]]); parents = np.array([-1, 0])
    body = np.c_[np.zeros(400), np.linspace(0, 0.5, 400), np.zeros(400)] + rng(0).normal(0, 0.01, (400, 3))
    antenna = np.c_[np.linspace(0.05, 0.8, 300), np.full(300, 0.5), np.zeros(300)]   # 0.8 long, beyond reach
    return np.vstack([body, antenna]), joints, parents

def test_antenna_gets_a_chain_that_covers_it():
    pts, j, p = stick_with_antenna(); out = extend_rig(pts, j, p)
    assert out["added"] >= 5
    d = distance_to_skeleton(torch.tensor(pts, dtype=torch.float32), torch.tensor(out["joints"]), torch.tensor(out["parents"]))
    assert (d > 0.25).float().mean() < 0.01

def test_no_far_region_adds_nothing():
    pts, j, p = stick_with_antenna(); out = extend_rig(pts[:400], j, p)
    assert out["added"] == 0 and (out["point_joint"] == -1).all() and np.array_equal(out["joints"], j)

def test_separate_regions_get_separate_branches():
    # two antennae at the top of the stick, on opposite sides: no added bone may link them
    ...   # assert every added joint's chain reaches an ORIGINAL joint without passing through the other antenna's joints

def test_bones_per_creature_are_capped():
    pts, j, p = stick_with_antenna(); assert extend_rig(pts, j, p, step=0.01, max_bones=4)["added"] <= 4

def test_extend_rig_is_deterministic():
    pts, j, p = stick_with_antenna(); a, b = extend_rig(pts, j, p), extend_rig(pts, j, p)
    assert np.array_equal(a["joints"], b["joints"]) and np.array_equal(a["point_joint"], b["point_joint"])
```

- [ ] **Step 2 : lancer et constater l'échec.** **Step 3 : implémenter.** **Step 4 : réussis**, suite verte. **Step 5 : commit** — `feat: appendage branches from geometric curve skeletons`.

### Task 2 : annexe, lecture par le dataset et contrôle des os

**Files :**
- Create : `scripts/build_appendage_annex.py`
- Modify : `data/axl/dataset.py`
- Test : `tests/test_appendage_annex.py`
- Modify : `docs/resultats.md`

**Interfaces :**
- Consumes : `extend_rig` (Task 1).
- Produces :
  - L'annexe `<cache_dir>/<split>_appendages.npz` contient :
    - `uuids` (ordre du dataset) ;
    - `joint_offsets` et `joints`, `parents` des **ajouts seulement**, avec parents en indices globaux du rig étendu ;
    - `point_offsets`, `point_index` (index du point dans la créature) et `point_joint` (articulation propriétaire), pour les seuls points réaffectés.
  - CLI `build_appendage_annex.py --cache-dir data/cache/axl --split {train,test} [--workers 8] [--max-shards N]`. Elle travaille en parallèle sur les créatures (`multiprocessing.Pool`) avec les points au repos du cache, et affiche la durée, la taille et le nombre médian d'os ajoutés.
  - `AXLDataset(..., appendages: bool = False, oversample: float = 1.0)` :
    - si `appendages`, il charge l'annexe, vérifie que ses uuids sont ceux du split et lève une `ValueError` sinon ;
    - `deformed()` renvoie le rig étendu, et la peau des points réaffectés devient `skin_idx[:, 0] = point_joint`, `skin_w = [255, 0, 0, 0]` ;
    - `__getitem__` multiplie par `oversample` la surface des points réaffectés avant `resample` (en augmentation) ;
    - nouvelle méthode `encoder_cloud(i: int, num_points: int, rng) -> Tensor`. Elle renvoie le nuage au repos tiré avec le même sur-tirage, pour le code z à l'évaluation.
  - `build_flow`, `train_axl.py` et `measure_haze.generate` lisent `data.appendages` et `data.oversample` dans la config.

- [ ] **Step 1 : tests qui échouent** (cache jouet de `tests/test_creature_flow._cache`, plus une créature avec une antenne sans os) :
  - `test_dataset_applies_annex` : articulations étendues et peau réaffectée ;
  - `test_annex_must_match_the_split` : `ValueError` ;
  - `test_augmentation_with_appendage_bones` : 50 tirages augmentés, nuages finis, branche masquée quand sa racine est absente ;
  - `test_oversample_raises_appendage_share` : la part des points d'appendice dans 20 nuages tirés avec `oversample=4` est supérieure à 2 fois celle sans sur-tirage.
- [ ] **Step 2 : lancer et constater l'échec.** **Step 3 : implémenter.** **Step 4 : réussis**, suite verte. **Step 5 : commit** — `feat: appendage annex read by the dataset, with thin-part oversampling`.
- [ ] **Step 6 : annexe du test** (`--split test`).
  - Contrôle des os : part des points (tous ensemble) à plus de 0.25 du squelette étendu, sur les 60 créatures d'évaluation et les 60 de validation, avant et après ajout.
  - Planche des rigs étendus de 12 créatures fixes, dont l'insecte `4d4e06ae` et le robot `6dfebcc9` : points colorés par articulation propriétaire, os d'origine en gris, os ajoutés en rouge. Elle va dans `docs/axl/plate_appendage_rigs.png`.
  - Consigner la durée, la taille et la médiane d'os ajoutés.
  - **Décision** : au-delà de 10 %, **STOP** et rapport à l'utilisateur. Entre 5 et 10 %, on continue en le notant. Si la planche montre des os parasites ou des os à travers le vide, on règle `reach`, `link` et `min_points` (consigner `Ruling:`) avant de continuer.
- [ ] **Step 7 : annexe d'entraînement** (`--split train`, en arrière-plan sur le CPU). Consigner la durée et la taille.

### Task 3 : génération, mesures et planches sur rigs étendus

**Files :**
- Modify : `scripts/measure_haze.py` (`generate` : squelette étendu et `encoder_cloud` quand la config a `data.appendages`), `scripts/evaluate_axl.py` (le dataset lit l'option de la config), `scripts/parts_plates.py` (idem, et codes sur `encoder_cloud`)
- Create : `configs/appendage_config.yaml` : copie de `axl_config.yaml` avec `data.appendages: true`, `data.oversample: 4.0`, `training.checkpoint_dir: checkpoints/appendage_trial`
- Test : `tests/test_measure_haze.py` (`test_generate_uses_extended_rig_and_encoder_cloud`, avec un faux flow qui enregistre ce qu'il reçoit)

- [ ] **Step 1 : test qui échoue.** **Step 2 : implémenter.** **Step 3 : réussis**, suite verte. **Step 4 : commit** — `feat: generation and measures on extended rigs`.
  - Les `real` des fichiers générés restent identiques à ceux des jeux existants, puisqu'ils viennent du même tirage. Le vérifier sur une créature, par l'égalité des tableaux.

### Task 4 : essai court, décision

- [ ] **Step 1 : fumée.** Une époque de 1600 créatures avec `appendage_config`. Consigner la vitesse, le pic mémoire et le nombre maximal d'articulations vu.
- [ ] **Step 2 : essai de ≤ 2 h.** Même budget que `base_2h` : `epochs × epoch_samples` choisis d'après la vitesse, plafond `--max-minutes 115`, dossier `checkpoints/appendage_trial`. Consigner `Ruling:`.
- [ ] **Step 3 : mesures.**
  - `generate` et `score` sur val et éval ;
  - `evaluate_axl --num 200` pour la sensibilité ;
  - `parts_plates` : `docs/axl/plate_appendage_trial_parents.png` et `_mix.png`.
- [ ] **Step 4 : section de `docs/resultats.md`** « Os pour les appendices : essai court ». Tableau `axl_v4` / `base_2h` / jetons / os, contrôle des os, planches. Commit.
- [ ] **Step 5 : décision, à l'utilisateur.** Lui montrer les chiffres et les planches. Si les critères de passage sont tenus : proposer l'entraînement long (tâches 6 à 8 du plan `2026-10-27-modele-corps-parties.md`, avec cette config), sur Kaggle après accord pour l'envoi. Sinon : rapport des écarts.
