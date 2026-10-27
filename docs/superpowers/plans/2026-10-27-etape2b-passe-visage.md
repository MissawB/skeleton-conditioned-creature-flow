# Étape 2b : passe visage et microbenchmark navigateur, plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** : un modèle de tête qui génère une tête structurée dans un repère local, raccordée au nuage global de `axl_v4` ; plus la mesure du temps de génération du modèle global dans le navigateur (ONNX Runtime Web, WebGPU).

**Architecture** :
- Un `HeadDataset` recadre chaque créature augmentée autour de son articulation de tête nommée (rayon fixe 0.25), puis ramène la tête et le squelette voisin à l'échelle unité.
- Un `CreatureDiT` plus petit apprend ces têtes par flow matching. Il est conditionné par le squelette local et par le $z$ de la créature entière, calculé par l'encodeur de forme figé de `axl_v4`.
- À la génération, la tête est replacée dans le repère de la créature et fondue dans le nuage global, avec un fondu radial au cou.

**Tech Stack** : PyTorch 2.11 (cu128), bf16, l'entraîneur existant (`pipeline/trainer.py`), ONNX (`torch.onnx.export(dynamo=True)`), onnxruntime (parité sur CPU), onnxruntime-web (WebGPU), Playwright ou Chrome DevTools via MCP.

**Spec** : `docs/superpowers/specs/2026-10-27-etape2b-passe-visage-design.md`. Il s'appuie sur le document de l'étape 2, à lire avec `git show bc0fe82^:docs/superpowers/specs/2026-10-25-creatures-toutes-especes-chimeres-design.md`.

## Global Constraints

- Python via `.venv\Scripts\python.exe` uniquement : jamais le Python système. Les paquets s'installent dans `.venv` et sont ajoutés à `requirements.txt`.
- Pur PyTorch, sans extension C++/CUDA compilée.
- Un seul job GPU à la fois. Les entraînements et évaluations longs se lancent en arrière-plan.
- Aucun checkpoint supprimé sans l'accord de l'utilisateur. `axl_v4` n'est pas réentraîné ; son encodeur de forme est utilisé figé.
- L'existant reste fonctionnel : toute la suite `pytest` reste verte (138 réussis, 1 sauté au départ).
- Créatures retenues pour la tête : uniquement celles qui ont une articulation nommée (`HEAD_WORDS` : head, skull, face, snout, beak, jaw ; « forehead » exclu). La passe visage est sautée pour les autres.
- Seuil de l'essai court : on lance le run complet si les têtes de la planche sont structurées **et** si l'écart médian généré → réel dans la tête, à l'échelle de la créature, est < **0.018**. Sinon, une seule passe de réglage, puis arrêt et rapport à l'utilisateur.
- Budget : la génération d'une tête prend moins d'1 s en PyTorch sur la RTX 4060. Le navigateur n'est qu'indicatif pour la tête. Pour la passe globale, la cible est 1 à 2 s.
- Les nombres consignés en français dans `docs/resultats.md`, comme les sections précédentes.

## Review Focus

- **Squelette local en forêt.** Quand l'ancêtre de l'articulation de tête sort du rayon, le squelette local a plusieurs racines (parents à -1). Le passage avant et la perte doivent rester finis. Test : Task 2, `test_forest_local_skeleton_is_finite`.
- **Squelette local d'une seule articulation** (tête sans enfant, cou hors rayon). Le recadrage et le modèle doivent fonctionner. Tests : Task 1, `test_single_joint_local_skeleton`, et Task 2, `test_forest_local_skeleton_is_finite` (cas J=1).
- **Encodeur figé qui dérive par l'EMA ou l'optimiseur.** Après des pas d'entraînement, les poids de l'encodeur de forme doivent être identiques à ceux de `axl_v4`. Test : Task 2, `test_body_encoder_stays_frozen`.
- **Nuage global vide près de la tête** (mauvaise génération globale). Le fondu doit quand même renvoyer les points de tête, sans erreur. Test : Task 3, `test_blend_with_no_body_points_near_the_head`.
- **Export ONNX avec un nombre de points ou d'articulations différent de celui de l'export.** La sortie doit égaler celle de PyTorch. Test : Task 6, `test_onnx_matches_torch_on_other_sizes`.

---

### Task 1 : données de tête

**Files :**
- Modify : `data/axl/dataset.py` (extraire la déformation de `__getitem__`)
- Create : `data/axl/head.py`
- Modify : `tests/axl_fixtures.py` (`prism_model(..., joint_names=None)`)
- Test : `tests/test_axl_head.py`

**Interfaces :**
- Produces :
  - `AXLDataset.deformed(i: int, rng: np.random.Generator) -> dict` : clés `points` (P, 3) au repos ou déformé, `area` (P,), `keep` (P,) bool, `joints`, `parents`, `presence` (np). C'est le corps de l'actuel `__getitem__`, sans le rééchantillonnage. `__getitem__` l'appelle, son comportement est inchangé.
  - `AXLDataset.shard_names(s: int) -> list[list[str]]` : noms de toutes les créatures d'un shard, en cache.
  - Dans `data/axl/head.py` : `HEAD_RADIUS = 0.25`, `SKELETON_REACH = 1.5` (en rayons) et `MIN_HEAD_POINTS = 300`.
  - `named_head(names: list[str], parents: np.ndarray) -> Optional[int]` : articulation nommée la moins profonde, ou `None`. Même règle que `pipeline.creature_eval.head_joint`, mais sans repli.
  - `local_skeleton(joints, parents, presence, head: int, radius: float, reach: float = SKELETON_REACH) -> (joints, parents, presence)`. Garde les articulations à moins de `reach * radius` de la tête, renumérote, met à -1 un parent hors sélection, et exprime le tout en `(j - joints[head]) / radius`. La tête est toujours gardée.
  - `HeadDataset(cache_dir, split, head_points=2048, body_points=2048, augment=True, radius=HEAD_RADIUS, max_shards=None)`. L'item contient :
    - `points` (head_points, 3) en repère local, normes ≤ 1 ;
    - `joints`, `parents`, `presence` locaux ;
    - `body_points` (body_points, 3) dans le repère de la créature ;
    - `center` (3,), la tête dans le repère de la créature ;
    - `group`, `uuid`.
  - `collate_heads(batch) -> dict` : `collate_skeletons` plus `body_points` et `center` empilés.
- Index de tête précalculé une fois par split : un tableau (créature → index de tête ou -1, nombre de points du nuage de base dans le rayon), mis en cache dans `<cache_dir>/<split>_heads.npz`, invalidé si la liste des uuids change. Sont exclues les créatures sans tête nommée et celles qui ont moins de `MIN_HEAD_POINTS` points de base dans le rayon. `self.excluded_heads` les compte.

- [ ] **Step 1 : écrire les tests qui échouent** dans `tests/test_axl_head.py`. Ils utilisent un cache construit comme `_cache` de `tests/test_axl_dataset.py`, avec une créature dont une articulation s'appelle `"Head"` et une autre sans nom de tête.
  - `test_deformed_then_resampled_matches_getitem_shapes` : `__getitem__` garde ses clés et ses formes.
  - `test_named_head_ignores_unnamed_and_forehead` : `named_head(["root", "forehead", "neck", "head", "head_end"], parents)` donne l'index de `"head"` ; `named_head(["a", "b"], ...)` donne `None`.
  - `test_local_skeleton_reroots_and_normalises` : la tête est à l'origine, chaque parent vaut -1 ou un index valide de la sélection, et toutes les normes sont ≤ `SKELETON_REACH`.
  - `test_single_joint_local_skeleton` : un squelette où seule la tête tombe dans le rayon donne `joints.shape == (1, 3)` et `parents == [-1]`.
  - `test_head_item_is_local_and_unit_scale` : `item["points"].norm(dim=1).max() <= 1 + 1e-5`, avec `points.shape == (2048, 3)` et `body_points.shape == (2048, 3)`.
  - `test_creatures_without_named_head_are_left_out` : `len(ds) == 1` et `ds.excluded_heads == 1`.
  - `test_head_dataset_pickles_without_open_memmaps` : `pickle.dumps(ds)` après un `ds[0]` ne contient pas de memmap (même vérification que pour `AXLDataset`).
- [ ] **Step 2 : lancer et vérifier l'échec.** `.venv\Scripts\python.exe -m pytest tests/test_axl_head.py -q`. Attendu : échec à l'import de `data.axl.head`.
- [ ] **Step 3 : implémenter `deformed` et `shard_names`, puis `data/axl/head.py`.** Le recadrage : `resample(points, area, keep & (|p - head| < radius), head_points, rng)`, puis `(p - head) / radius`. Le corps pour $z$ : `resample(points, area, keep, body_points, rng)`. Sans augmentation : `area` vaut 1 et `keep` vaut `True`.
- [ ] **Step 4 : relancer les tests.** `.venv\Scripts\python.exe -m pytest tests/test_axl_head.py tests/test_axl_dataset.py -q`. Attendu : tous réussis.
- [ ] **Step 5 : commit.** `git commit -m "feat: head crops of Articulation-XL creatures in a local frame"`

### Task 2 : flow matching de tête avec encodeur de corps figé

**Files :**
- Modify : `models/creature_flow.py` (extraire le calcul de $z$ dans une méthode)
- Create : `models/head_flow.py`
- Test : `tests/test_head_flow.py`

**Interfaces :**
- Consumes : `collate_heads` de la Task 1 (clés `points`, `joints`, `parents`, `presence`, `joint_mask`, `body_points`).
- Produces :
  - `CreatureFlowMatching._shape_code(self, batch: dict, x_1: Tensor) -> (z, kl)` : le code actuel, déplacé, sans changement de comportement.
  - `HeadFlowMatching(dit: CreatureDiT, body_encoder: ShapeEncoder, body_scale: float, z_drop_prob=0.3, ot_iters=20)` : sous-classe de `CreatureFlowMatching` avec `stochastic_z=False`. `_shape_code` renvoie `body_encoder(body_points * body_scale)[0]`, calculé en `no_grad` et en mode eval. L'encodeur a `requires_grad=False`.
  - `HeadFlowMatching.encode_body(body_points: Tensor) -> Tensor` : le $z$ utilisé à la génération.
  - `sample(...)` est hérité tel quel.
  - `load_body_encoder(checkpoint: str, z_dim: int) -> (ShapeEncoder, float)` : lit les clés `shape_encoder.*` et `dit.data_scale` de `ema_state`, et renvoie l'encodeur et l'échelle du corps.

- [ ] **Step 1 : écrire les tests qui échouent.**
  - `test_shape_code_refactor_keeps_creature_loss` : sous seed fixe, `CreatureFlowMatching.loss_from_batch` donne la même valeur qu'avant le refactor. Lancer ce test et noter la valeur **avant** de modifier `creature_flow.py`, puis la figer dans le test.
  - `test_head_z_is_the_frozen_body_code` : un hook sur `dit.z_proj` reçoit exactement `body_encoder(body_points * body_scale)[0]` pour les éléments non abandonnés.
  - `test_body_encoder_stays_frozen` : après 3 pas de `Trainer.train_epoch` sur un petit `HeadDataset` (fixture de la Task 1), les poids de `body_encoder` et ceux de sa copie EMA sont égaux (`torch.equal`) à l'état initial.
  - `test_forest_local_skeleton_is_finite` : un lot avec un squelette à deux racines et un squelette à une seule articulation donne une perte et des gradients finis.
- [ ] **Step 2 : lancer et vérifier l'échec.** `.venv\Scripts\python.exe -m pytest tests/test_head_flow.py -q`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter `_shape_code` et `models/head_flow.py`.** Garder l'encodeur dans `CreatureModel` pour que le checkpoint reste autonome, mais figé.
- [ ] **Step 4 : relancer les tests.** `.venv\Scripts\python.exe -m pytest tests/test_head_flow.py tests/test_creature_flow.py -q`. Attendu : tous réussis.
- [ ] **Step 5 : commit.** `git commit -m "feat: head flow matching conditioned on the frozen body shape code"`

### Task 3 : génération de la tête et fondu au cou

**Files :**
- Create : `pipeline/face_pass.py`
- Test : `tests/test_face_pass.py`

**Interfaces :**
- Consumes :
  - `named_head`, `local_skeleton` et `HEAD_RADIUS` (Task 1) ;
  - `HeadFlowMatching.encode_body` et `sample` (Task 2).
- Produces :
  - `generate_head(head_fm, joints, parents, presence, names, body_z, num_points=2048, num_steps=10, generator=None) -> Optional[Tensor]` : une créature à la fois, repère de la créature en entrée. Renvoie `None` si `named_head` vaut `None`. Sinon, génère en local et renvoie `p * HEAD_RADIUS + center`.
  - `blend_head(body: Tensor, head: Tensor, center: Tensor, radius=HEAD_RADIUS, inner=0.6, generator=None) -> Tensor`. On note $d$ la distance au centre et $s = \text{smoothstep}((d/radius - inner)/(1 - inner))$, entre 0 et 1.
    - Un point du corps est gardé avec la probabilité $s$.
    - Un point de tête est gardé avec la probabilité $1 - s$.
    - Les points de tête au-delà de `radius` sont éliminés.
    - Le résultat est la concaténation, de taille variable.
  - `head_gap(generated_head: Tensor, real: Tensor, center: Tensor, radius=HEAD_RADIUS) -> float` : écart médian, à l'échelle de la créature, des points générés à moins de `radius` du centre vers les vrais points à moins de `radius` du centre.

- [ ] **Step 1 : écrire les tests qui échouent.**
  - `test_blend_removes_body_inside_and_head_outside` : aucun point du corps à $d <$ `inner*radius`, aucun point de tête à $d >$ `radius`, et tous les points du corps à $d \ge$ `radius` sont gardés.
  - `test_blend_fades_across_the_neck` : sur des nuages uniformes, la part de points du corps gardés croît avec $d$ dans la bande, sur 4 tranches.
  - `test_blend_with_no_body_points_near_the_head` : un corps entièrement à $d > 2\,$`radius` renvoie ce corps plus les points de tête à $d <$ `inner*radius`, sans erreur.
  - `test_generate_head_is_none_without_named_head` et `test_generate_head_lands_on_the_head_joint` : avec un petit `HeadFlowMatching` aléatoire, tous les points sont dans `radius * (1 + marge)` autour de l'articulation, la marge restant libre (un modèle non entraîné déborde ; vérifier seulement le recentrage par la moyenne, à `radius` près).
  - `test_head_gap_is_zero_on_the_real_head`.
- [ ] **Step 2 : lancer et vérifier l'échec.** `.venv\Scripts\python.exe -m pytest tests/test_face_pass.py -q`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter `pipeline/face_pass.py`.**
- [ ] **Step 4 : relancer les tests.** `.venv\Scripts\python.exe -m pytest tests/test_face_pass.py -q`. Attendu : tous réussis.
- [ ] **Step 5 : commit.** `git commit -m "feat: face pass generation and neck blend"`

### Task 4 : configuration et script d'entraînement de la tête

**Files :**
- Create : `configs/head_config.yaml`, `scripts/train_head.py`
- Test : `tests/test_train_head.py`

**Interfaces :**
- Consumes :
  - `HeadDataset` et `collate_heads` (Task 1) ;
  - `HeadFlowMatching` et `load_body_encoder` (Task 2) ;
  - `sampling_weights` ;
  - `Trainer`.
- Produces :
  - `build_head_flow(cfg: dict) -> HeadFlowMatching`, utilisé par l'évaluation.
  - `configs/head_config.yaml` :
    - `data` : `cache_dir` vaut `data/cache/axl`, `head_points` 2048, `body_points` 2048, `animal_ratio` 0.7, `num_workers` 6 ;
    - `model` : `hidden_dim` 192, `num_layers` 6, `num_heads` 6, `z_dim` 64, `data_scale` mesuré (step 3) ;
    - `body_checkpoint` : `checkpoints/axl_v4/model_epoch_010.pt` ;
    - `training` : les valeurs de `axl_config.yaml` (cosinus, warmup 1000, bf16, EMA 0.995, `z_drop_prob` 0.3, `ot_iters` 20, batch 16), avec `num_epochs` 8 et `checkpoint_dir` `checkpoints/head_v1`.
  - CLI : `scripts/train_head.py [--config] [--resume] [--max-shards N] [--epochs N] [--checkpoint-dir DIR]`. Les deux dernières options servent à l'essai court sans toucher à la config. Le script affiche le nombre de têtes exclues, puis par époque la même ligne que `train_axl.py`.

- [ ] **Step 1 : écrire le test qui échoue.** `test_build_head_flow_loads_the_body_encoder` : avec un checkpoint de corps factice écrit dans `tmp_path` (un `CreatureModel` aléatoire sauvegardé sous la forme `{"ema_state": ...}`), `build_head_flow(cfg)` a un encodeur égal à celui du checkpoint et une `body_scale` égale à son `data_scale`.
- [ ] **Step 2 : lancer et vérifier l'échec.** `.venv\Scripts\python.exe -m pytest tests/test_train_head.py -q`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter, puis mesurer `data_scale`.** Calculer l'écart-type des `points` de 500 items augmentés de `HeadDataset("data/cache/axl", "train")`. `data_scale` vaut 1 / écart-type, arrondi à 0.1 ; l'écrire dans la config avec un commentaire qui cite la mesure. Ensuite, essai de fumée : `.venv\Scripts\python.exe scripts/train_head.py --max-shards 2 --epochs 1 --checkpoint-dir <scratchpad>/head_smoke`. Attendu : une ligne `Epoch 001/001`, une perte finie, 0 pas sautés, un checkpoint écrit.
- [ ] **Step 4 : relancer les tests.** `.venv\Scripts\python.exe -m pytest tests/test_train_head.py -q`. Attendu : réussi.
- [ ] **Step 5 : commit.** `git commit -m "feat: head model config and training script"`

### Task 5 : évaluation et planche de la passe visage

**Files :**
- Create : `scripts/evaluate_head.py`
- Test : `tests/test_evaluate_head.py`

**Interfaces :**
- Consumes :
  - `build_head_flow` (Task 4) ;
  - `generate_head`, `blend_head` et `head_gap` (Task 3) ;
  - `load_flow` et `generate` de `scripts/evaluate_axl.py` (modèle global).
- Produces :
  - CLI : `scripts/evaluate_head.py --checkpoint PATH [--config configs/head_config.yaml] [--num 200] [--plate PNG]`.
  - Sur `--num` créatures de test avec tête nommée (même tirage pondéré 70/30, `rng` seed 0, `torch.manual_seed(0)`), le script affiche :
    - l'écart dans la tête de `axl_v4` et celui de la passe visage, avec $z$ et en squelette seul (`head_gap`, médiane) ;
    - la sensibilité au squelette local à $z$ fixé : la fonction `skeleton_sensitivity` de `pipeline/creature_eval.py`, adaptée à la tête dans `pipeline/face_pass.py` sous le nom `head_skeleton_sensitivity` ;
    - le temps par tête ;
    - le JSON des résultats.
  - Planche : les 12 créatures de la planche de l'étape 2a (même tirage `default_rng(42)`, 8 animaux et 4 humanoïdes, celles sans tête nommée remplacées par la suivante du tirage). Colonnes : vraie tête à 8192 points, tête `axl_v4` à 8192 points, passe visage avec $z$, passe visage en squelette seul, chacune en vue de face (x, y) et de profil (z, y), colorées par profondeur. Plus une vue du corps entier assemblé (`blend_head`), pour juger le cou.

- [ ] **Step 1 : écrire le test qui échoue.** `test_plate_indices_skip_creatures_without_named_head` : une fonction `plate_indices(ds, heads_named: np.ndarray, seed=42) -> list[int]` renvoie 12 index, tous avec une tête nommée, dans l'ordre du tirage.
- [ ] **Step 2 : lancer et vérifier l'échec.** `.venv\Scripts\python.exe -m pytest tests/test_evaluate_head.py -q`.
- [ ] **Step 3 : implémenter le script.** Vérifier qu'il tourne de bout en bout sur le checkpoint de fumée de la Task 4 avec `--num 16 --plate <scratchpad>/plate_smoke.png`. Attendu : des chiffres finis et une planche écrite.
- [ ] **Step 4 : relancer les tests.** `.venv\Scripts\python.exe -m pytest -q`. Attendu : toute la suite verte.
- [ ] **Step 5 : commit.** `git commit -m "feat: face pass evaluation and plate"`

### Task 6 : export ONNX du modèle global et parité

**Files :**
- Create : `scripts/export_onnx.py`
- Modify : `requirements.txt` (`onnx`, `onnxscript`, `onnxruntime`, avec des versions figées compatibles avec torch 2.11)
- Test : `tests/test_export_onnx.py`

**Interfaces :**
- Produces :
  - `export_velocity(dit: CreatureDiT, path: str, num_points=2048, num_joints=32) -> None` : exporte `dit(x_t, t, joints, parents, presence, joint_mask, z)` pour B = 1, avec les axes dynamiques `points` (N) et `joints` (J). Le `data_scale` est appliqué hors du graphe, comme dans `CreatureFlowMatching.sample`.
  - CLI : `scripts/export_onnx.py --checkpoint checkpoints/axl_v4/model_epoch_010.pt --out bench/webgpu/model.onnx --sample-out bench/webgpu/sample.json`. Le JSON contient une créature de test : squelette, $z$ encodé, et le nuage PyTorch de référence pour le bruit de seed 0 exporté avec lui.
- Un opérateur non exportable (scatter, boucle de `_ancestors`, masque) se réécrit de façon équivalente dans le modèle, en restant testé par la suite existante, ou se calcule hors du graphe et devient une entrée. Chaque contournement est consigné en `Ruling:`.

- [ ] **Step 1 : écrire les tests qui échouent.**
  - `test_onnx_matches_torch` : un petit `CreatureDiT` aléatoire exporté, comparé dans onnxruntime CPU à N = 2048 et J = 32, avec un écart max < 1e-3.
  - `test_onnx_matches_torch_on_other_sizes` : le même fichier, utilisé à N = 4096 et J = 7, puis à N = 512 et J = 60, avec un écart max < 1e-3.
- [ ] **Step 2 : lancer et vérifier l'échec.** `.venv\Scripts\python.exe -m pytest tests/test_export_onnx.py -q`.
- [ ] **Step 3 : installer les dépendances dans `.venv`, puis implémenter.**
- [ ] **Step 4 : relancer les tests, puis exporter `axl_v4`.** `.venv\Scripts\python.exe -m pytest tests/test_export_onnx.py -q`, puis la CLI. Attendu : tests réussis, et `model.onnx` et `sample.json` écrits. `bench/webgpu/*.onnx` va dans `.gitignore`.
- [ ] **Step 5 : commit.** `git commit -m "feat: ONNX export of the creature velocity network"`

### Task 7 : essai court du modèle de tête et point de décision

Tâche opérationnelle, sans code nouveau sauf correctif.

- [ ] **Step 1 : lancer l'essai court en arrière-plan.** `.venv\Scripts\python.exe scripts/train_head.py --epochs 3 --checkpoint-dir checkpoints/head_trial`, environ 1 h 15 à 26 échantillons/s. Attendu : 3 lignes d'époque, perte décroissante, 0 pas sautés.
- [ ] **Step 2 : évaluer.** `.venv\Scripts\python.exe scripts/evaluate_head.py --checkpoint checkpoints/head_trial/model_epoch_003.pt --num 200 --plate docs/axl/plate_head_trial.png`.
- [ ] **Step 3 : décider.** On lance le run complet si l'écart dans la tête avec $z$ est < 0.018 **et** si la planche montre des têtes structurées (regarder l'image). Sinon, une seule passe de réglage, consignée en `Ruling:` : rayon, `head_points` ou taille du modèle, puis nouvel essai court. Si elle échoue aussi : **arrêt** et rapport à l'utilisateur, avec la planche et les chiffres. Dans tous les cas, envoyer la planche à l'utilisateur.
- [ ] **Step 4 : consigner dans le ledger** les chiffres, la décision et la planche.

### Task 8 : run complet et résultats

- [ ] **Step 1 : lancer le run complet en arrière-plan** (seulement si la Task 7 a dit « go »). `.venv\Scripts\python.exe scripts/train_head.py`, 8 époques dans `checkpoints/head_v1`, environ 3 h 30.
- [ ] **Step 2 : évaluer.** `.venv\Scripts\python.exe scripts/evaluate_head.py --checkpoint checkpoints/head_v1/model_epoch_008.pt --num 200 --plate docs/axl/plate_head_v1.png`.
- [ ] **Step 3 : documenter.** Dans `docs/resultats.md`, ajouter la section « Passe visage (head_v1) » : tableau des écarts dans la tête (`axl_v4`, passe visage avec $z$, en squelette seul), sensibilité au squelette local, temps d'entraînement et de génération, lien vers la planche, limites observées (cou, humanoïdes et animaux).
- [ ] **Step 4 : commit, puis envoyer la planche à l'utilisateur.** `git commit -m "docs: face pass results (head_v1)"`

### Task 9 : microbenchmark WebGPU

**Files :**
- Create : `bench/webgpu/index.html`, `bench/webgpu/bench.js`
- Modify : `.gitignore`, `docs/resultats.md`

**Interfaces :**
- Consumes : `model.onnx` et `sample.json` (Task 6).
- Produces : une page qui charge `onnxruntime-web` depuis cdn.jsdelivr.net, en version exacte figée (la plus récente publiée depuis au moins deux semaines qui supporte WebGPU). Elle crée une session avec `executionProviders: ["webgpu"]` et `powerPreference` réglable par `?power=low-power|high-performance`.
  - Pour N dans {2048, 4096, 8192}, elle génère avec Euler 10 en JS, et un tour de chauffe non compté. Les résultats sont exposés dans `window.benchResults = [{points, seconds, adapter}]` et affichés en tableau.
  - À N = 2048, avec le bruit de `sample.json`, elle compare au nuage PyTorch de référence : écart max affiché.

- [ ] **Step 1 : servir la page.** `.venv\Scripts\python.exe -m http.server 8765 --directory bench/webgpu`, en arrière-plan.
- [ ] **Step 2 : piloter Chrome ou Edge par Playwright ou Chrome DevTools (MCP).** Ouvrir `http://localhost:8765/?power=high-performance`, attendre `window.benchResults` (longueur 3), lire l'écart de parité. Attendu : un écart max < 1e-2, sinon diagnostiquer avant de publier un temps. Recommencer avec `?power=low-power` et noter l'adaptateur réellement obtenu.
- [ ] **Step 3 : arrêter le serveur, consigner.** Dans `docs/resultats.md`, ajouter une section « Génération dans le navigateur » : tableau points → secondes par créature, adaptateur, et le nombre de points retenu pour la passe globale (le plus grand qui tient en 2 s sur la RTX 4060, avec la valeur sur le GPU intégré s'il a été obtenu). Mesurer aussi le modèle de tête s'il existe, en réutilisant `export_velocity`.
- [ ] **Step 4 : commit.** `git commit -m "feat: WebGPU microbenchmark of the creature model"`

---

## Avenant du 2026-10-27 : têtes denses (choix de l'utilisateur après l'essai court)

L'essai court a échoué : écart dans la tête de 0.032, contre un seuil de 0.018. La cause est la densité. Le cache n'a que 8192 points par créature, soit environ 200 à 300 points sur une tête humanoïde ; recadrer et agrandir ces points n'ajoute aucune information. L'utilisateur a choisi de construire des données denses autour des têtes. Les tâches 8 et 9 (run complet et benchmark) sont remplacées par les tâches 10 à 12. Le benchmark WebGPU de la tâche 9 a déjà été fait, sur `axl_v4`.

### Task 10 : cache dense des têtes

**Files :** Create `data/axl/build_heads.py`, `scripts/build_head_cache.py` ; Test `tests/test_build_heads.py`

**Interfaces :**
- `head_frame(raw_joints, cached_joints, cached_scale, R) -> centre` : retrouve la normalisation du cache à partir des articulations brutes et normalisées, avec `cached = (raw @ R - centre) * scale`.
- `process_head(row, cached: dict, num_points, rng, radius=HEAD_RADIUS) -> dict` :
  - `cached` contient `joints`, `parents`, `names` et `scale`, ceux du shard principal ;
  - les faces candidates sont celles dont un sommet ou le centre est à moins de 1.5 rayon de la tête ;
  - les points sont tirés selon l'aire, et ceux hors du rayon rejetés, jusqu'à `num_points` ;
  - chaque point garde ses poids de peau (`point_skin`, top 4) ;
  - `ValueError` si aucune surface n'est proche de la tête.
- `build_head_row_group(split, index, cache_dir, out_dir, num_points, open_fn) -> (kept, rejected)` : shard `out_dir/split/rgNNNN.npz` avec `points` (f16, repère de la créature), `skin_idx`, `skin_w` (u8), `point_offsets`, `uuids`. Il ne traite que les uuids du shard principal qui ont une tête nommée (`named_head`). La construction reprend là où elle s'est arrêtée, comme `build_split`.
- CLI : `scripts/build_head_cache.py --split train|test --cache data/cache/axl --out data/cache/axl_heads --points 8192 --workers N`.
- Tests :
  - `test_head_frame_recovers_the_cache_normalisation` ;
  - `test_dense_head_points_lie_within_the_radius_and_on_the_cached_surface` : tous les points sont à moins de 0.25 de la tête, et à 0.02 près d'un point du cache principal construit avec le même maillage ;
  - `test_creatures_without_named_head_get_no_dense_head`.

### Task 11 : `HeadDataset` sur les têtes denses

- `AXLDataset.deformed` renvoie aussi `rest_joints` et `params` (ou `None` sans augmentation), pour déformer d'autres points avec le même tirage.
- `HeadDataset(..., dense_dir: Optional[str])` : s'il est fourni, le recadrage est tiré des points denses, déformés avec les mêmes `params` que le corps (`deform`, et `keep_mask` pour les parties retirées). Les créatures retenues sont celles qui ont une tête dense. `min_head_points` ne sert plus que sans `dense_dir`.
- `scripts/evaluate_head.py` mesure l'écart et dessine la colonne « réel » sur la tête dense quand elle existe.
- `configs/head_config.yaml` : `dense_dir: data/cache/axl_heads` ; `data_scale` est remesuré.
- Tests :
  - `test_dense_head_crop_is_deformed_like_the_body` : l'écart médian entre la tête recadrée, ramenée dans le repère de la créature, et les points du corps près de la tête est < 0.02 sous augmentation ;
  - `test_dense_head_dataset_keeps_only_creatures_with_a_dense_head`.

### Task 12 : nouvel essai court, décision, puis run complet

Même règle que la tâche 7 : 3 époques, évaluation, seuil 0.018 **et** planche structurée. Si l'essai passe, run complet comme dans la tâche 8, puis documentation. Sinon, arrêt et rapport à l'utilisateur, sans autre réglage.

---

## Avenant 2 du 2026-10-27 : code propre aux têtes (piste 2, choisie par l'utilisateur)

Le second essai a échoué : 0.028. Le diagnostic de surapprentissage (0.012 sur sa propre tête contre 0.028 sur la tête d'une autre créature) met en cause le conditionnement, pas l'architecture.

### Task 13 : modèle de tête avec son propre code

**Files :** Modify `scripts/train_head.py`, `scripts/evaluate_head.py`, `configs/head_config.yaml` ; Test `tests/test_train_head.py`, `tests/test_evaluate_head.py`

**Interfaces :**
- `build_head_flow(cfg)` : si `cfg["model"]["head_code"]` est vrai, renvoie un `CreatureFlowMatching(dit, ShapeEncoder(z_dim), z_drop_prob, ot_iters, stochastic_z=False)`. Son encodeur est entraînable et lit les recadrages de tête, en unités de données. Sinon, le comportement actuel (`HeadFlowMatching`, encodeur du corps figé) est conservé.
- `head_code(head_fm, head_points_local) -> z` dans `scripts/evaluate_head.py` : le code d'une tête réelle, dans le repère local unité ; il vaut `head_fm.encode` sur au plus 2048 points.
- `evaluate_head.py` choisit le code selon le modèle :
  - code du corps pour un `HeadFlowMatching` ;
  - sinon, code de la vraie tête dense du test (points dans le rayon, ramenés en local).
- Config : `head_code: true`, `checkpoint_dir: checkpoints/head_v3`.
- Tests :
  - `test_build_head_flow_with_head_code_trains_its_own_encoder` : un `CreatureFlowMatching` est renvoyé, ses paramètres d'encodeur demandent un gradient, et z vu par `z_proj` vaut `encoder(points * data_scale)` ;
  - `test_head_code_reads_the_local_head` : le z obtenu vaut `encode` sur les points sous-échantillonnés, et il est déterministe.

### Task 14 : troisième essai court, décision, puis run complet

Même règle que la tâche 12 : 3 époques dans `checkpoints/head_trial3`, seuil de 0.018 **et** planche structurée. En cas de succès, run complet (tâche 8) puis documentation ; en cas d'échec, arrêt et rapport.
