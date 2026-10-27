# Nouveau modèle du corps qui garde les parties : plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** : un modèle du corps dont la représentation de forme garde les parties sans os (ailes, antennes, formes cubiques) et se mélange de façon logique. Mesure principale : points perdus à plus de 0.25 du squelette, de 52 % à moins de 30 %.

**Architecture** :
- Le code z de 64 nombres, calculé sur 512 points (le `ShapeEncoder` actuel sous-échantillonne à 512), est remplacé par **K = 32 jetons de forme**.
- Ces jetons viennent d'un encodeur à requêtes apprises qui lit 2048 points.
- `CreatureDiT` reçoit, dans chaque bloc, une attention croisée des points vers les jetons, initialisée à zéro. Avec `num_shape_tokens = 0`, il reste exactement `axl_v4`.
- La perte de flow matching peut donner plus de poids aux points loin du squelette.
- Le mélange de contrôle est une interpolation jeton par jeton, sur le squelette du parent dominant.

**Tech Stack** : PyTorch 2.11 (cu128), bf16 en local, l'entraîneur existant, ONNX/onnxruntime (parité), CLI `kaggle` (jeu de données privé, noyau GPU), Playwright pour le banc navigateur existant (`bench/webgpu`).

**Spec** : `docs/superpowers/specs/2026-10-27-modele-corps-parties-design.md`.

## Global Constraints

- Python via `.venv\Scripts\python.exe` uniquement, jamais le Python système. Les paquets s'installent dans `.venv` et vont dans `requirements.txt`. Pas de contournement SSL.
- Pur PyTorch, sans extension compilée. Le modèle reste exportable en ONNX.
- `axl_v4`, la passe visage et le nettoyeur restent fonctionnels. Un checkpoint `axl_v4` doit se charger et produire la même sortie qu'avant.
- Un seul job GPU local à la fois ; les jobs longs tournent en arrière-plan.
- Confirmer avant tout envoi vers Kaggle (taille annoncée), tout merge, toute suppression de checkpoint. L'utilisateur pousse lui-même.
- Toute la suite `pytest` reste verte (188 réussis, 1 sauté au départ).
- Buts (60 créatures d'évaluation de `scripts/measure_haze.py`, sortie brute du générateur, sans nettoyeur) :
  - points perdus à plus de 0.25 du squelette : moins de **30 %** (52 % pour `axl_v4`) ;
  - points perdus au total : moins de **18 %** (31 %) ;
  - part de points générés à plus de 0.05 : au plus **34.7 %** ;
  - sensibilité au squelette : au moins **0.19** ;
  - planche des parents et planche de mélange jugées par l'utilisateur.
- « Perdu » : aucun point généré à moins de **0.03** du point réel. Distance au squelette : distance au plus proche segment os-parent.
- **Arrêt tôt** : essai court local de **≤ 2 h** contre une base `axl_v4` entraînée **avec le même budget**. On s'arrête si les points perdus loin du squelette ne baissent pas d'au moins **10 points** sur cette base.
- **Avant Kaggle** : montrer chiffres et deux planches à l'utilisateur. On s'arrête s'il juge que le mélange donne des débris ou des superpositions.
- **Budget Kaggle** : au plus **30 h**.
- **Planche de mélange** : 6 paires de créatures très différentes, dosages 10 / 50 / 90 %, squelette du parent dominant.
- Nombres consignés en français dans `docs/resultats.md`.

## Review Focus

- **Ancien checkpoint.** `axl_v4` (`num_shape_tokens` absent de la config) doit se charger sans clé manquante ni inattendue et donner exactement la même vitesse qu'avant. Test : Task 2, `test_without_tokens_matches_previous_model`.
- **Génération sans code** (z None, ou jetons abandonnés en entraînement). Le modèle à jetons doit fonctionner et rester fini. Test : Task 2, `test_token_model_without_code`.
- **Nuage plus petit que l'entrée de l'encodeur** (par exemple 512 points pour un encodeur à 2048). L'encodeur doit rendre K jetons sans erreur. Test : Task 2, `test_token_encoder_small_cloud`.
- **Squelette avec bourrage ou à une seule articulation** (`joint_mask` faux, parents -2 ; aucun segment). La distance au squelette doit ignorer le bourrage et se rabattre sur la distance à l'articulation. Test : Task 1, `test_distance_to_skeleton_ignores_padding_and_single_joint`.
- **Export ONNX du modèle à jetons** avec d'autres nombres de points et d'articulations. Parité avec PyTorch. Test : Task 2, `test_token_onnx_matches_torch_on_other_sizes`.

---

### Task 1 : mesure des parties perdues

**Files :**
- Modify : `pipeline/creature_eval.py`, `scripts/measure_haze.py`
- Test : `tests/test_creature_eval.py` (création), `tests/test_measure_haze.py`

**Interfaces :**
- Produces :
  - `distance_to_skeleton(points: Tensor (N,3), joints: Tensor (J,3), parents: Tensor (J,), mask: Optional[Tensor (J,) bool] = None) -> Tensor (N,)`. C'est la distance au plus proche segment (articulation, parent), pour les articulations du masque dont le parent est ≥ 0 et dans le masque. Sans aucun segment, c'est la distance à la plus proche articulation. Fonctionne sur CPU et CUDA.
  - `lost_stats(gen: Tensor, real: Tensor, joints, parents, threshold=0.03, far=0.25) -> dict`, avec les clés `lost` (part des points réels sans point généré à moins de `threshold`), `lost_far` (même chose sur les points réels à plus de `far` du squelette), `far_share`.
  - Dans `measure_haze.py score` :
    - le JSON gagne `"lost": {...}` (médianes par créature de `lost_stats` sur le brut), et `"lost_cleaned"` si `--cleaner` ;
    - les squelettes sont relus dans `AXLDataset(cfg_axl["data"]["cache_dir"], "test", augment=False)` à partir de `indices` (articulations au repos, même repère que `real`) ;
    - option `--axl-config configs/axl_config.yaml`.
  - `generate` accepte un checkpoint d'un autre modèle du corps par `--config` (via `build_flow`, Task 2). La sortie va dans `data/cache/haze/<nom>_eval_8192.npz`, etc.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_distance_to_skeleton_on_one_bone():
    joints = torch.tensor([[0., 0, 0], [1., 0, 0]]); parents = torch.tensor([-1, 0])
    d = distance_to_skeleton(torch.tensor([[0.5, 0.2, 0], [2., 0, 0]]), joints, parents)
    assert torch.allclose(d, torch.tensor([0.2, 1.0]), atol=1e-6)

def test_distance_to_skeleton_ignores_padding_and_single_joint():
    joints = torch.tensor([[0., 0, 0], [9., 9, 9]]); parents = torch.tensor([-1, -2])
    d = distance_to_skeleton(torch.tensor([[0., 0.3, 0]]), joints, parents, mask=torch.tensor([True, False]))
    assert torch.allclose(d, torch.tensor([0.3]), atol=1e-6)

def test_lost_stats_counts_far_points():
    joints = torch.tensor([[0., 0, 0], [0., 1, 0]]); parents = torch.tensor([-1, 0])
    real = torch.tensor([[0., 0.5, 0.01], [0.5, 0.5, 0]])        # near the bone, and 0.5 away
    s = lost_stats(real[:1].clone(), real, joints, parents)       # only the near point is generated
    assert s["lost"] == 0.5 and s["lost_far"] == 1.0 and s["far_share"] == 0.5
```
Dans `tests/test_measure_haze.py`, ajouter `test_score_reports_lost_parts`. Il utilise un npz minimal plus un faux dataset injecté par `monkeypatch` sur `measure_haze._skeletons`, une fonction `_skeletons(indices, axl_config) -> list[(joints, parents)]` à créer. Il vérifie que `results["lost"]` contient `lost` et `lost_far`.

- [ ] **Step 2 : lancer et constater l'échec** — `pytest tests/test_creature_eval.py tests/test_measure_haze.py -v`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter.** Projection sur les segments vectorisée, en blocs de 4096 points (comme l'état des lieux du scratchpad, `parts_recon2.py`).
- [ ] **Step 4 : relancer** → réussis ; suite complète verte.
- [ ] **Step 5 : remesurer `axl_v4`** — `score --generated data/cache/haze/eval_8192.npz`.
  - Attendu : `lost` ≈ 0.31 et `lost_far` ≈ 0.52 (état des lieux : 0.306 pour tous les points mis ensemble, 0.522 au-delà de 0.25).
  - Les médianes par créature peuvent différer de ces taux globaux. Consigner les deux valeurs et prendre comme référence **la médiane par créature**, mesurée par ce script. Consigner `Ruling:`.
- [ ] **Step 6 : commit** — `feat: lost-part measurement by distance to the skeleton`.

### Task 2 : jetons de forme dans le modèle du corps

**Files :**
- Create : `models/shape_tokens.py`
- Modify : `models/creature_dit.py`, `models/creature_flow.py` (masque d'abandon généralisé), `scripts/train_axl.py` (`build_flow`), `scripts/export_onnx.py` (`export_velocity` avec jetons)
- Test : `tests/test_shape_tokens.py`, `tests/test_creature_dit.py`, `tests/test_export_onnx.py`

**Interfaces :**
- Produces :
  - `ShapeTokenEncoder(num_tokens: int = 32, token_dim: int = 128, hidden_dim: int = 256, num_points: int = 2048, num_layers: int = 2, num_heads: int = 4)`.
    - `forward(points (B,N,3)) -> (tokens (B,K,token_dim), logvar zeros (B,K,token_dim))`. Elle a la même signature que `ShapeEncoder`, pour que `CreatureFlowMatching._shape_code` marche sans changement avec `stochastic_z=False`.
    - Sous-échantillonnage au-delà de `num_points` : aléatoire en entraînement, à pas fixe en eval, comme `ShapeEncoder`.
    - Traits des points : MLP sur des traits de Fourier des positions.
    - Chaque couche : attention croisée des requêtes apprises vers les points, puis auto-attention des jetons, puis FFN (pré-norme).
  - `CreatureDiT(..., num_shape_tokens: int = 0)`. Avec 0, aucun nouveau paramètre : le `state_dict` est identique.
    - Avec K > 0, `z_dim` est la taille d'un jeton, et `z` est attendu de forme (B, K, z_dim).
    - Le conditionnement global prend `z_proj(z.mean(1))`.
    - Chaque bloc est suivi d'une attention croisée points → jetons (`nn.MultiheadAttention`, pré-norme), dont la sortie est multipliée par une porte `nn.Parameter(torch.zeros(hidden_dim))`.
    - `z=None` : jetons nuls (zéros), comme le code nul actuel.
  - `CreatureFlowMatching.loss_from_batch` : le masque d'abandon de z devient `view(B, *[1] * (z.dim() - 1))`.
  - `build_flow(cfg)` lit `model.num_shape_tokens` (0 par défaut) et `model.encoder_points` (2048 par défaut). Avec K > 0, il construit `ShapeTokenEncoder(num_tokens=K, token_dim=m["z_dim"], num_points=m.get("encoder_points", 2048))`.
  - `export_velocity(dit, path, num_points, num_joints)` : l'entrée `z` a la forme (1, K, z_dim) si `dit.num_shape_tokens > 0`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_without_tokens_matches_previous_model():           # tests/test_creature_dit.py
    torch.manual_seed(0); old = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8)
    torch.manual_seed(0); new = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=8, num_shape_tokens=0)
    assert old.state_dict().keys() == new.state_dict().keys()
    args = tiny_inputs(); assert torch.equal(old(*args), new(*args))

def test_token_model_shapes_and_zero_gate():
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=16, num_shape_tokens=8)
    args = tiny_inputs(); tokens = torch.randn(args[0].shape[0], 8, 16)
    out = dit(*args, z=tokens)
    assert out.shape == args[0].shape
    # zero gates and zero z_proj: an untrained model does not depend on the tokens yet
    assert torch.equal(out, dit(*args, z=torch.randn_like(tokens)))

def test_token_model_without_code():
    dit = CreatureDiT(hidden_dim=32, num_layers=2, num_heads=4, z_dim=16, num_shape_tokens=8)
    assert torch.isfinite(dit(*tiny_inputs(), z=None)).all()

def test_token_encoder_shapes_and_eval_determinism():       # tests/test_shape_tokens.py
    enc = ShapeTokenEncoder(num_tokens=8, token_dim=16, hidden_dim=32, num_points=256).eval()
    x = torch.rand(2, 1000, 3)
    a, _ = enc(x); b, _ = enc(x)
    assert a.shape == (2, 8, 16) and torch.equal(a, b)

def test_token_encoder_small_cloud():
    enc = ShapeTokenEncoder(num_tokens=8, token_dim=16, hidden_dim=32, num_points=2048).eval()
    assert enc(torch.rand(1, 512, 3))[0].shape == (1, 8, 16)

def test_token_flow_trains_one_step():                       # loss finite, tokens dropped with z_drop_prob 0.5
    fm = build_flow(tiny_cfg(num_shape_tokens=8))
    loss = fm.loss_from_batch(tiny_batch()); loss.backward()
    assert torch.isfinite(loss) and fm.model.shape_encoder.queries.grad is not None
```
`tiny_inputs`, `tiny_cfg` et `tiny_batch` sont des aides des fichiers de test. Elles construisent un squelette aléatoire en arbre, comme `_inputs` dans `tests/test_export_onnx.py`. Dans `tests/test_export_onnx.py`, ajouter deux tests sur un `CreatureDiT` à 8 jetons dont les portes et `z_proj` sont réinitialisés au hasard :
- `test_token_onnx_matches_torch` à (2048, 32) ;
- `test_token_onnx_matches_torch_on_other_sizes` à (4096, 7) et (512, 60), avec un écart max < 1e-3.

- [ ] **Step 2 : lancer et constater l'échec** — `pytest tests/test_shape_tokens.py tests/test_creature_dit.py tests/test_export_onnx.py -v`. Attendu : échecs à l'import ou sur l'argument inconnu `num_shape_tokens`.
- [ ] **Step 3 : implémenter** les interfaces ci-dessus.
- [ ] **Step 4 : relancer** → réussis ; suite complète verte. Vérifier en plus que `scripts/evaluate_axl.py --checkpoint checkpoints/axl_v4/model_epoch_010.pt --num 20` charge sans erreur.
- [ ] **Step 5 : commit** — `feat: shape tokens for the body model (encoder, per-block token attention, ONNX)`.

### Task 3 : poids des points loin du squelette dans la perte

**Files :**
- Modify : `models/creature_flow.py`, `scripts/train_axl.py` (`build_flow` lit `training.far_weight`)
- Test : `tests/test_creature_flow.py`

**Interfaces :**
- Consumes : `distance_to_skeleton` (Task 1).
- Produces :
  - `point_weights(points (B,N,3), joints (B,J,3), parents (B,J), joint_mask (B,J), far_weight: float, reach: float = 0.25) -> Tensor (B,N)`, qui vaut `1 + far_weight * clamp(d / reach, 0, 1)` avec d = `distance_to_skeleton`, en unités de créature. On normalise par la moyenne de chaque nuage, pour garder l'échelle de la perte.
  - `CreatureFlowMatching(..., far_weight: float = 0.0)`. Avec 0, la perte est strictement identique à l'actuelle. Sinon, l'erreur par point est pondérée par `point_weights`, calculé sur les points cibles x_1, en données ramenées en unités de créature (/ `data_scale`).

- [ ] **Step 1 : tests qui échouent** :
  - `test_far_weight_zero_keeps_loss` : même graine, même lot, `far_weight=0` contre le code d'avant (perte égale à 1e-7 près) ;
  - `test_point_weights_grow_away_from_bones` : un os, deux points à 0 et à 0.5 du segment, `far_weight=2`. Le rapport des poids vaut 3 (avant normalisation, la fonction a une option `normalize=False`).
- [ ] **Step 2 : lancer** → échec.
- [ ] **Step 3 : implémenter.**
- [ ] **Step 4 : relancer** → réussis ; suite verte.
- [ ] **Step 5 : commit** — `feat: optional loss weight on points far from the skeleton`.

### Task 4 : configuration, essais de fumée et essai court contre la base

**Files :**
- Create : `configs/parts_config.yaml`
- Modify : `scripts/train_axl.py` (options `--max-minutes`, `--epoch-samples`, `--epochs`, `--checkpoint-dir`, `--mixed-precision`, comme `scripts/train_cleaner.py`)
- Test : `tests/test_train_axl.py` (création)
- Modify : `docs/resultats.md`

**Interfaces :**
- Produces :
  - `configs/parts_config.yaml` : copie de `configs/axl_config.yaml` avec ces changements dans `model` et `training` :
    - `model` : `z_dim: 128`, `num_shape_tokens: 32`, `encoder_points: 2048` ;
    - `training` : `far_weight: 1.0`, `checkpoint_dir: checkpoints/parts_v1` ;
    - le reste est inchangé, y compris `z_drop_prob: 0.3` et `stochastic_z: false`.
  - CLI de `train_axl.py` : `--epoch-samples` passe à `WeightedRandomSampler(num_samples=...)`. `--max-minutes` arrête proprement et sauve, en chronométrant toute l'époque (entraînement + sauvegarde) : c'est la leçon de la relecture du nettoyeur.

- [ ] **Step 1 : test qui échoue** — `test_train_axl_time_budget_stops_and_saves`.
  - Données : shard du fixture `tests/axl_fixtures.py` ; CPU, `--epoch-samples 4`, `--epochs 3`, `--max-minutes 0.0001`.
  - Attendu : une seule époque, un checkpoint sauvé, puis l'arrêt.
- [ ] **Step 2 : lancer** → échec (option inconnue).
- [ ] **Step 3 : implémenter** ; tests réussis ; suite verte ; commit `feat: time budget and epoch size options in body training`.
- [ ] **Step 4 : fumée** — 1 époque de 200 échantillons avec `parts_config` (GPU).
  - Attendu : perte finie, pic mémoire < 7.5 Go.
  - Consigner les échantillons par seconde pour les deux configs (`axl_config` et `parts_config`).
- [ ] **Step 5 : fixer le budget de l'essai court.** Pour chaque modèle, choisir `epochs × epoch_samples` de façon que le cosinus se termine en ≈ 110 min, d'après sa vitesse mesurée : même durée, pas même nombre d'échantillons. Consigner `Ruling:`.
- [ ] **Step 6 : base** — `train_axl.py --config configs/axl_config.yaml --checkpoint-dir checkpoints/base_2h ...` (arrière-plan, ≤ 2 h).
- [ ] **Step 7 : nouveau modèle** — `train_axl.py --config configs/parts_config.yaml --checkpoint-dir checkpoints/parts_trial ...` (arrière-plan, ≤ 2 h).
- [ ] **Step 8 : mesures.** Pour les deux modèles :
  - `measure_haze generate --set val` puis `--set eval` (8192) avec leur config, puis `score` ;
  - `evaluate_axl.py --num 200` pour la sensibilité au squelette.
  - Consigner : `lost`, `lost_far`, `out>0.05` et la couverture, sur val et eval, plus la sensibilité.

### Task 5 : planches des parents et de mélange, et décision avant Kaggle

**Files :**
- Create : `scripts/parts_plates.py`
- Test : `tests/test_parts_plates.py`
- Modify : `docs/resultats.md`

**Interfaces :**
- Consumes : `select_creatures`, `_generate` de `measure_haze.py` ; `build_flow`, `load_flow`.
- Produces :
  - `distinct_pairs(clouds: list[Tensor], num_pairs: int = 6) -> list[tuple[int,int]]` : choix glouton de paires disjointes, par distance de Chamfer décroissante entre nuages réels.
  - `mix_codes(z_a, z_b, dose_a: float) -> Tensor` = `dose_a * z_a + (1 - dose_a) * z_b`. Le squelette est celui de A si `dose_a >= 0.5`, sinon celui de B (`dominant_parent(dose_a) -> str`).
  - `parent_indices(ds, evaluation) -> list[int]` : les 6 premières créatures d'évaluation, plus la première créature d'évaluation dont un nom d'articulation contient `horn`, `ear`, `antenna` ou `wing` et qui n'est pas déjà présente.
  - CLI `parts_plates.py --config --checkpoint --out-prefix docs/axl/plate_parts_trial` :
    - planche des parents `<prefix>_parents.png` (réel / généré, vues de côté et de face) ;
    - planche de mélange `<prefix>_mix.png` (6 paires × colonnes A réel, 90 %, 50 %, 10 %, B réel).
    - Paires choisies parmi les 60 créatures d'évaluation. Génération à 8192 points, graine fixe par cellule.

- [ ] **Step 1 : tests qui échouent** :
  - `test_distinct_pairs_are_disjoint_and_farthest_first` (4 nuages jouets) ;
  - `test_mix_codes_extremes` (`dose_a=1` donne z_a ; tokens de forme (B, K, D) acceptés) ;
  - `test_dominant_parent` (0.9 → "a", 0.5 → "a", 0.1 → "b").
- [ ] **Step 2 : lancer** → échec. **Step 3 : implémenter.** **Step 4 : relancer** → réussis, suite verte, commit `feat: parent and mixing plates`.
- [ ] **Step 5 : planches** de la base `base_2h` et de `parts_trial`.
- [ ] **Step 6 : section `docs/resultats.md`** « Modèle à jetons : essai court » : tableau base / nouveau (val et eval), sensibilité, planches. Commit.
- [ ] **Step 7 : décision.**
  - Si `lost_far` (eval) du nouveau modèle n'est pas inférieur d'au moins **0.10** à celui de `base_2h` : **STOP**, rapport à l'utilisateur ; le reste du plan n'est pas exécuté.
  - Sinon : **STOP pour l'utilisateur**. Lui montrer les chiffres et les deux planches, lui demander s'il voit des débris ou des superpositions dans le mélange, et lui demander l'accord pour l'envoi vers Kaggle, avec la taille exacte (Task 6, Step 5).

### Task 6 : outillage Kaggle

**Files :**
- Create : `scripts/kaggle_job.py`, `kaggle/kernel.py`
- Modify : `requirements.txt` (`kaggle`, version installée), `.gitignore` (`build/`)
- Test : `tests/test_kaggle_job.py`

**Interfaces :**
- Produces :
  - `make_bundle(out_dir: str, extra_files: dict[str, str]) -> list[str]`. Il appelle `git archive HEAD` sur `models/`, `data/`, `pipeline/`, `scripts/`, `configs/`, `kaggle/` et `requirements.txt`, ajoute les `extra_files` (checkpoint de reprise, `val_8192.npz`) et écrit `dataset-metadata.json` (`id: MissawB/creature-body-code`).
  - `cache_dataset(cache_dir: str, out_dir: str) -> int`. Il prépare le dossier du jeu de données `MissawB/axl-cache-train` : liens physiques (sinon copies) des shards `train/rg*.npz` du cache complet, puisque l'augmentation par le squelette a besoin des poids de peau. Il écrit `dataset-metadata.json` et renvoie la taille en octets.
  - `kernel_metadata(minutes: int, config: str) -> dict`. Il renvoie `id: MissawB/creature-body-train`, `code_file: kernel.py`, `kernel_type: script`, `is_private: true`, `enable_gpu: true`, `enable_internet: false`, `dataset_sources: [MissawB/axl-cache-train, MissawB/creature-body-code]`.
  - `kaggle/kernel.py` :
    - copie le code et la reprise ;
    - choisit `--mixed-precision bf16` si `torch.cuda.is_bf16_supported()`, sinon `no` ;
    - affiche le GPU et la version de torch ;
    - lance `scripts/train_axl.py --config <config> --resume --checkpoint-dir /kaggle/working/checkpoints --max-minutes <minutes>`, avec `cache_dir` remplacé par le chemin du jeu de données (option `--cache-dir` à ajouter à `train_axl.py` dans cette tâche).

- [ ] **Step 1 : tests qui échouent** :
  - `test_bundle_contains_only_code_and_given_files` : ni `data/cache`, ni `checkpoints`, ni `build`, ni `kaggle.json` ;
  - `test_kernel_metadata_is_private_gpu_offline` ;
  - `test_cache_dataset_links_train_shards_only` (cache jouet).
- [ ] **Step 2 : lancer** → échec. **Step 3 : implémenter**, installer `kaggle` dans `.venv`. **Step 4 : réussis**, suite verte, commit `feat: Kaggle job tooling for body training`.
- [ ] **Step 5 : préparer sans envoyer** : relever les tailles exactes, qui entrent dans le message de la Task 5, Step 7. **Attendre l'accord.**
- [ ] **Step 6 : après accord** :
  - `kaggle datasets create` pour les deux jeux de données, privés par défaut, sans `--public` ;
  - noyau de fumée de 10 min.
  - Attendu : GPU affiché, une époque réduite, un checkpoint.
  - Si torch ne supporte pas le GPU attribué (P100), consigner `Ruling:` (T4 via `machine_shape`, ou version de torch fixée).
  - Mesurer la vitesse, puis fixer `epochs × epoch_samples` pour ≤ 27 h, avec une marge sur les 30 h. Consigner `Ruling:` et committer la config.

### Task 7 : entraînement long sur Kaggle (≤ 30 h)

**Files :** aucun fichier de code. Le ledger tient le décompte des heures.

- [ ] **Step 1 : sessions de ≤ 11.5 h.**
  - `kernel --minutes 690`, `kaggle kernels push`, surveillance en arrière-plan toutes les 20 min.
  - `kaggle kernels output ... -p checkpoints/parts_v1`.
  - Heures et pertes au ledger.
- [ ] **Step 2 : reprise.** `bundle --resume <dernier>`, puis `kaggle datasets version` (accord de la Task 5 étendu à ces versions du même jeu de code privé, à dire à l'utilisateur à chaque envoi). Continuer jusqu'à la fin des époques ou des 30 h.
- [ ] **Step 3 : choix du checkpoint** sur la validation (`lost_far` le plus bas, sensibilité ≥ 0.19). Consigner `Ruling:`.

### Task 8 : évaluation finale, export, rapport et décision

**Files :**
- Modify : `docs/resultats.md`, mémoire `creatures-all-species.md`

- [ ] **Step 1 : chiffres sur eval** (`score`, `evaluate_axl.py --num 200`), comparés aux buts. Le résultat avec le nettoyeur `cleaner_trial` en finition est consigné à titre indicatif seulement.
- [ ] **Step 2 : planches** `docs/axl/plate_parts_parents.png` et `docs/axl/plate_parts_mix.png`.
- [ ] **Step 3 : export ONNX** (`scripts/export_onnx.py` adapté au modèle à jetons : `--config`, et code `z` du fichier d'exemple aux formes des jetons) et parité. Temps dans le navigateur avec le banc `bench/webgpu`, mesuré comme pour `axl_v4` (section « Génération dans le navigateur »).
- [ ] **Step 4 : rapport** — section « Modèle à jetons » de `docs/resultats.md` (chiffres, planches, heures Kaggle, rulings importants), mise à jour de la mémoire, commit.
- [ ] **Step 5 : décision à l'utilisateur.**
  - Chiffres et planches passent : succès, et l'étape des chimères peut s'appuyer dessus.
  - Sinon : rapport des écarts, et l'utilisateur tranche.
