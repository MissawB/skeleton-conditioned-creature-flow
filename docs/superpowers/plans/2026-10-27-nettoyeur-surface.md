# Nettoyeur de surface appris : plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** : un réseau séparé qui ramène sur la surface les points du flou de `axl_v4`. La part de points à plus de 0.05 doit passer de 35 % à moins de 10 %, sans perte de couverture, et les grandes parties doivent devenir lisibles sur la planche.

**Architecture** :
- `SurfaceCleaner` lit, pour chaque point, ses 64 plus proches voisins dans le nuage bruité. C'est un PointNet local à deux niveaux, **sans aucune mise en commun globale**, ce qui l'empêche d'inventer une forme moyenne. Il prédit un déplacement vers la surface.
- Il est entraîné uniquement sur de vraies surfaces du cache. On en tire un sous-échantillon à densité variable (2048, 4096 ou 8192 points), qu'on perturbe par une loi calibrée sur le flou réel.
- La cible est le vecteur qui va du point bruité au plus proche point propre.
- À l'application, on fait 1 à 3 passes, en recalculant les voisins à chaque passe.
- Mesures, essai court et évaluation tournent en local ; l'entraînement long se fait sur Kaggle.

**Tech Stack** : PyTorch 2.11 (cu128), l'entraîneur existant (`pipeline/trainer.py`, EMA, reprise sur checkpoint), ONNX (`torch.onnx.export(dynamo=True)`) et onnxruntime pour la parité, CLI `kaggle` (jeux de données privés, noyaux GPU).

**Spec** : `docs/superpowers/specs/2026-10-27-nettoyeur-surface-design.md`.

## Global Constraints

- Python via `.venv\Scripts\python.exe` uniquement, jamais le Python système. Les paquets s'installent dans `.venv` et vont dans `requirements.txt`. Pas de contournement SSL.
- Pur PyTorch, sans extension compilée. Le nettoyeur reste exportable en ONNX.
- `axl_v4` (`checkpoints/axl_v4/model_epoch_010.pt`) n'est ni modifié ni réentraîné. Le code z et le générateur ne sont pas touchés.
- Un seul job GPU local à la fois. Les jobs longs tournent en arrière-plan.
- Confirmer avec l'utilisateur avant tout envoi vers Kaggle (taille exacte annoncée), tout merge, toute suppression de checkpoint. L'utilisateur pousse lui-même.
- L'existant reste fonctionnel : toute la suite `pytest` reste verte (169 réussis, 1 sauté au départ).
- Buts, sur les 60 créatures d'évaluation à 8192 points avec z :
  - moins de **10 %** des points à plus de **0.05** ;
  - couverture médiane ≤ **0.022** et p90 ≤ **0.051**, ou au plus la référence remesurée ;
  - une planche où chaque grande partie a un contour net (jugement de l'utilisateur).
- **Arrêt tôt** : si l'essai court local (≤ 1 h) ne descend pas **sous 25 %** au-delà de 0.05, on s'arrête et on fait un rapport ; c'est le plan B, hors de ce plan.
- **Budget Kaggle** : au plus **30 h** de GPU au total, en sessions de 12 h au plus.
- **Fin** : si un seul critère passe (les chiffres ou la planche), l'utilisateur tranche.
- Les nombres sont consignés en français dans `docs/resultats.md`, comme dans les sections précédentes.

## Review Focus

- **Nuage plus petit que k** (moins de 64 points, par exemple une tête recadrée maigre). `SurfaceCleaner` doit utiliser `min(k, N)` voisins sans erreur. Test : Task 3, `test_fewer_points_than_k`.
- **Localité.** Déplacer des points loin d'un point (hors de ses voisins) ne doit pas changer son déplacement prédit. Test : Task 3, `test_prediction_is_local`.
- **Sélection d'évaluation qui fuit dans la validation.** Les 60 créatures de validation, sur lesquelles on choisit passes et checkpoint, doivent être disjointes des 60 d'évaluation. Test : Task 1, `test_validation_set_excludes_evaluation_set`.
- **Export réduit qui diverge du cache.** `SurfaceDataset` doit rendre les mêmes points sur un shard réduit et sur le shard complet d'origine. Test : Task 5, `test_reduced_export_reads_like_full_cache`.
- **Bundle Kaggle qui embarque des données locales ou des secrets** (`data/cache`, `checkpoints/` en dehors de celui de reprise, `kaggle.json`). Test : Task 5, `test_bundle_contains_only_code_and_given_files`.

---

### Task 1 : script de mesure du flou (protocole de l'exploration)

**Files :**
- Create : `scripts/measure_haze.py` (à partir de `haze_recon.py` dans le scratchpad, sans les filtres)
- Test : `tests/test_measure_haze.py`

**Interfaces :**
- Produces :
  - `select_creatures(ds: AXLDataset, num: int, seed: int, exclude: Sequence[int] = ()) -> np.ndarray`. C'est le tirage pondéré 70/30 sans remise, `np.random.default_rng(seed).choice(pool, num, replace=False, p=w / w.sum())`, sur `pool` = indices hors `exclude`. Avec `seed=0` et `exclude=()`, on retrouve exactement le tirage de l'exploration.
  - `haze_stats(gen: Tensor (N,3), real: Tensor (M,3)) -> dict`, avec les clés `prec_med`, `prec_p90`, `out>0.02`, `out>0.05`, `cov_med`, `cov_p90` (définitions du §4 bis de la spec ; plus proche voisin par `torch.cdist`, sur le GPU si disponible).
  - `perfect_stats(real) -> dict` = `haze_stats(real[::2], real[1::2])`.
  - Sous-commande `generate --checkpoint --set {eval,val,mixed} --points {8192,2048} --out PATH.npz`, qui écrit `real` (K, 8192, 3) float16, `gen` (K, P, 3) float16, `indices`, `groups`, `uuids`.
    - `eval` : seed 0, 60 créatures.
    - `val` : seed 1, 60 créatures, en excluant `eval`.
    - `mixed` : 20 paires tirées de `eval` par `default_rng(2)`, squelette de la première, `z = 0.5 * (z_a + z_b)`.
    - Génération : `np.random.seed(n)` avant `ds[i]`, `z = fm.encode(real[::4])`, `manual_seed(n)`, 10 pas.
  - Sous-commande `score --generated PATH [--plate PNG]`. Elle affiche les médianes des stats sur les créatures, par groupe et au total, plus le générateur parfait, et la ligne JSON finale `{"raw": {...}, "perfect": {...}}`. La planche a 6 lignes (les 6 premières créatures du fichier) et les colonnes réel / brut, en vue de côté (z, y) comme dans `haze_recon.py`. La Task 4 ajoute le nettoyé.
- Fichiers produits (git-ignorés) : `data/cache/haze/{eval_8192,eval_2048,val_8192,mixed_8192}.npz`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_haze_stats_on_offset_plane():
    real = plane(4096)                       # z = 0, x, y uniform in [-1, 1]
    gen = real + torch.tensor([0, 0, 0.1])
    s = haze_stats(gen, real)
    assert s["out>0.05"] == 1.0 and abs(s["prec_med"] - 0.1) < 1e-3

def test_perfect_stats_is_small_on_dense_plane():
    assert perfect_stats(plane(8192))["out>0.05"] == 0.0

def test_select_creatures_is_deterministic(fake_ds):
    assert (select_creatures(fake_ds, 10, 0) == select_creatures(fake_ds, 10, 0)).all()

def test_validation_set_excludes_evaluation_set(fake_ds):
    ev = select_creatures(fake_ds, 10, 0)
    assert not set(select_creatures(fake_ds, 10, 1, exclude=ev)) & set(ev)
```
`fake_ds` est un objet minimal qui a `groups` (30 « animal », 20 « humanoid ») et `__len__`.

- [ ] **Step 2 : lancer, constater l'échec** — `.venv\Scripts\python.exe -m pytest tests/test_measure_haze.py -v` → échec à l'import de `scripts.measure_haze`.
- [ ] **Step 3 : écrire `scripts/measure_haze.py`** (fonctions ci-dessus, trois sous-commandes ; en tête, `sys.path` comme dans `scripts/train_head.py`).
- [ ] **Step 4 : relancer les tests** → 4 réussis.
- [ ] **Step 5 : remesurer la référence (GPU, arrière-plan)** — `generate --set eval --points 8192`, puis `score` sur ce fichier.
  Attendu : brut ≈ 35 % au-delà de 0.05, couverture ≈ 0.022 / 0.051, parfait 0 %. Si les chiffres diffèrent, la valeur remesurée devient la référence (spec §4 bis). Consigner `Ruling:` avec les nombres.
- [ ] **Step 6 : générer les autres jeux** — `eval_2048`, `val_8192`, `mixed_8192`. Consigner les stats brutes de `val_8192` et `eval_2048`.
- [ ] **Step 7 : commit** — `feat: haze measurement script (exploration protocol, eval/val/mixed sets)`.

### Task 2 : surfaces d'entraînement et loi de perturbation

**Files :**
- Create : `data/surfaces.py`
- Test : `tests/test_surfaces.py`

**Interfaces :**
- Produces :
  - `SurfaceDataset(cache_dir: str, split: str, num_points: int = 8192, augment: bool = True, max_shards: Optional[int] = None)`.
    - Il lit dans chaque `rg*.npz` les seules clés `points` (float16), `point_offsets`, `uuids`, `groups`. Il fonctionne donc sur le cache complet comme sur l'export réduit.
    - `groups` est un attribut, pour l'échantillonneur 70/30.
    - L'item est `{"points": Tensor (num_points, 3) float32}` : un tirage sans remise parmi les points de la créature, avec remise s'il en manque.
    - Augmentation :
      - rotation autour de l'axe vertical (y), uniforme sur ±180° ;
      - échelle par axe, U(0.9, 1.1) ;
      - miroir sur x avec une probabilité de 0.5 ;
      - ensuite, renormalisation pour que le nuage tienne dans la sphère unité.
  - `PerturbConfig(sigma_min=0.005, sigma_max=0.08, tail_fraction=0.2, tail_scale=2.5)` (dataclass, valeurs initiales calibrées à la Task 4).
  - `perturb(clean: Tensor (B,P,3), num_points: int, cfg: PerturbConfig, generator: Optional[torch.Generator] = None) -> Tensor (B,num_points,3)`.
    - On tire `num_points` indices sans remise par créature, puis on ajoute un bruit gaussien isotrope d'écart-type σ.
    - σ est tiré par créature, log-uniforme entre `sigma_min` et `sigma_max`.
    - Une part `tail_fraction` des points reçoit un bruit multiplié par `tail_scale`.
    - Le calcul se fait sur le device de `clean`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_reads_points_only_shard(tmp_path):        # shard with points/point_offsets/uuids/groups and no skin keys
    ds = SurfaceDataset(write_points_shard(tmp_path), "train", num_points=256, augment=False)
    assert ds[0]["points"].shape == (256, 3) and len(ds.groups) == len(ds)

def test_augmented_cloud_fits_unit_sphere(tmp_path):
    ds = SurfaceDataset(write_points_shard(tmp_path), "train", num_points=256)
    assert ds[0]["points"].norm(dim=1).max() <= 1.0 + 1e-5

def test_zero_noise_returns_clean_points():
    clean = torch.rand(2, 500, 3)
    noisy = perturb(clean, 200, PerturbConfig(sigma_min=0, sigma_max=0, tail_fraction=0))
    assert torch.cdist(noisy, clean).min(dim=2).values.max() < 1e-6

def test_noise_grows_with_sigma():
    clean = plane(4096)[None]
    d = [torch.cdist(perturb(clean, 1024, PerturbConfig(s, s, 0, 1)), clean).min(2).values.median() for s in (0.01, 0.05)]
    assert d[1] > 3 * d[0]

def test_perturb_is_deterministic_with_generator():
    clean = torch.rand(1, 300, 3)
    a, b = (perturb(clean, 100, PerturbConfig(), torch.Generator().manual_seed(0)) for _ in range(2))
    assert torch.equal(a, b)
```

- [ ] **Step 2 : lancer et constater l'échec** — `pytest tests/test_surfaces.py -v`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter `data/surfaces.py`**. Mmap avec `_npz_memmap` de `data/axl/dataset.py` ; les memmaps sont rouverts dans chaque worker, comme `AXLDataset.__getstate__`.
- [ ] **Step 4 : relancer les tests** → 5 réussis.
- [ ] **Step 5 : commit** — `feat: surface dataset (points only) and haze perturbation model`.

### Task 3 : le nettoyeur, sa perte et son export ONNX

**Files :**
- Create : `models/surface_cleaner.py`
- Modify : `scripts/export_onnx.py` (ajouter `export_cleaner` ; `main` inchangé)
- Test : `tests/test_surface_cleaner.py`, `tests/test_export_onnx.py`

**Interfaces :**
- Consumes : `PerturbConfig` et `perturb` (Task 2).
- Produces :
  - `SurfaceCleaner(k: int = 64, hidden: int = 128, offset_scale: float = 10.0)`, avec `forward(points: Tensor (B,N,3)) -> Tensor (B,N,3)` (le déplacement, en unités de créature).
    - Calcul des voisins : `torch.cdist` puis `topk(min(k, N), largest=False)` sur `points`. Le point lui-même fait partie de ses voisins.
    - Arête : `(p_j - p_i) * offset_scale` et sa norme, soit 4 valeurs.
    - MLP1 de 4 → 64 → `hidden`, puis max sur les voisins, ce qui donne g.
    - On concatène h_j et g, puis MLP2 de 2·`hidden` → `hidden` → `hidden`, puis max sur les voisins.
    - Tête de `hidden` → 64 → 3, divisée par `offset_scale`. La dernière couche est initialisée à zéro, pour un déplacement nul au départ.
    - Activation GELU. Les requêtes sont traitées par blocs de 4096 points, pour tenir en mémoire à 8192.
  - `SurfaceCleaner.clean(points: Tensor (B,N,3), passes: int = 2) -> Tensor`. À chaque passe, `points = points + self(points)`. Mode eval et `no_grad`.
  - `CleanerTraining(cleaner: SurfaceCleaner, perturb_cfg: PerturbConfig, densities=(2048, 4096, 8192), queries: int = 1024)`. Il expose `.model` (= `cleaner`, pour `Trainer`/EMA) et `loss_from_batch(batch: dict) -> Tensor` :
    - lire `batch["points"]` (B, 8192, 3) et le placer sur le device de `cleaner` ;
    - tirer une densité N par batch parmi `densities` ;
    - calculer `noisy = perturb(clean, N, cfg)` ;
    - choisir `queries` points au hasard ;
    - poser `target = nn(noisy_q, clean) - noisy_q` ;
    - la perte est l'erreur quadratique moyenne × `offset_scale²`, calculée en float32.
    - Pour que seuls les points de requête soient calculés, `forward` accepte un argument facultatif `query_idx: LongTensor (B,Q)`.
  - `export_cleaner(cleaner, path, num_points=2048)` : entrée `points` (1, N, 3), N dynamique de 64 à 65536, sortie `displacement`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_initial_displacement_is_zero():
    assert SurfaceCleaner()(torch.rand(2, 300, 3)).abs().max() == 0

def test_fewer_points_than_k():
    assert SurfaceCleaner(k=64)(torch.rand(1, 20, 3)).shape == (1, 20, 3)

def test_prediction_is_local():
    c = randomized(SurfaceCleaner(k=16))                    # final layer re-initialised randomly
    x = torch.rand(1, 200, 3) * 0.2
    far = torch.cat([x, torch.rand(1, 50, 3) + 5], 1)
    moved = far.clone(); moved[:, 200:] += 3
    assert torch.allclose(c(far)[:, :200], c(moved)[:, :200], atol=1e-6)

def test_translation_invariant():
    c = randomized(SurfaceCleaner(k=16)); x = torch.rand(1, 200, 3)
    assert torch.allclose(c(x), c(x + 0.7), atol=1e-5)

def test_query_idx_matches_full_forward():
    c = randomized(SurfaceCleaner(k=16)); x = torch.rand(2, 300, 3); q = torch.randint(0, 300, (2, 40))
    assert torch.allclose(c(x, query_idx=q), torch.gather(c(x), 1, q[..., None].expand(-1, -1, 3)), atol=1e-6)

def test_learns_to_flatten_a_noisy_plane():                 # 300 Adam steps on planes, CPU
    tr = CleanerTraining(SurfaceCleaner(k=16, hidden=32), PerturbConfig(0.02, 0.02, 0, 1), densities=(512,), queries=256)
    train(tr, lambda: {"points": plane(2048)[None].repeat(4, 1, 1)}, steps=300)
    noisy = perturb(plane(2048)[None], 512, PerturbConfig(0.02, 0.02, 0, 1))
    assert tr.model.clean(noisy, passes=1)[..., 2].abs().median() < 0.5 * noisy[..., 2].abs().median()
```
`plane(n)` (z = 0) et `randomized` sont des aides du fichier de test. Dans `tests/test_export_onnx.py`, deux tests :
- `test_cleaner_onnx_matches_torch` : écart max < 1e-4 à 2048 points ;
- `test_cleaner_onnx_matches_torch_on_other_sizes` : 300 et 5000 points.

- [ ] **Step 2 : lancer et constater l'échec** — `pytest tests/test_surface_cleaner.py tests/test_export_onnx.py -v`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter `models/surface_cleaner.py` et `export_cleaner`**.
- [ ] **Step 4 : relancer** → tous réussis, et la suite complète reste verte.
- [ ] **Step 5 : commit** — `feat: local surface cleaner (kNN PointNet), training loss, ONNX export`.

### Task 4 : entraînement, calibration du bruit, essai court local et arrêt tôt

**Files :**
- Create : `scripts/train_cleaner.py`, `configs/cleaner_config.yaml`
- Test : `tests/test_train_cleaner.py`
- Modify : `docs/resultats.md` (section « Nettoyeur de surface : essai court »)

**Interfaces :**
- Consumes : `SurfaceDataset`, `PerturbConfig` (Task 2) ; `SurfaceCleaner`, `CleanerTraining` (Task 3) ; `haze_stats` (Task 1) ; `Trainer`, `sampling_weights`.
- Produces :
  - `configs/cleaner_config.yaml`.
    - `data` : `cache_dir: data/cache/axl`, `num_points: 8192`, `animal_ratio: 0.7`, `num_workers: 4`, `epoch_samples: 20000`.
    - `model` : `k: 64`, `hidden: 128`, `offset_scale: 10.0`.
    - `perturb` : les champs de `PerturbConfig`.
    - `training` :
      - `batch_size: 8`, `queries: 1024`, `densities: [2048, 4096, 8192]` ;
      - `learning_rate: 0.0005`, `lr_schedule: cosine`, `warmup_steps: 500`, `min_lr_ratio: 0.1`, `weight_decay: 0.00001` ;
      - `num_epochs: 40`, `mixed_precision: "no"`, `ema_decay: 0.995`, `save_every: 1` ;
      - `checkpoint_dir: checkpoints/cleaner_v1`, `device: cuda`.
    - `validation` : `path: data/cache/haze/val_8192.npz`, `passes: [1, 2, 3]`.
  - `validate(cleaner, path: str, passes: Sequence[int]) -> dict[int, dict]`. Il renvoie les médianes de `haze_stats` par nombre de passes, sur le jeu de validation.
  - CLI `train_cleaner.py --config --resume --max-shards N --max-minutes M --checkpoint-dir --cache-dir --epochs` :
    - échantillonneur `WeightedRandomSampler` 70/30 avec `num_samples=epoch_samples` ;
    - à chaque époque, une ligne de perte, puis `validate` ;
    - la boucle s'arrête proprement, en sauvant le checkpoint, quand le temps écoulé plus la durée de la dernière époque dépasserait `max-minutes` ;
    - `--val-path` remplace `validation.path` (sur Kaggle, le fichier est dans le bundle de code).
  - Dans `scripts/measure_haze.py` :
    - `score` reçoit les options `--cleaner CKPT --passes K`. Le JSON gagne alors `"cleaned"` et `"ms_per_creature"`, et la planche gagne la colonne nettoyé.
    - Nouvelle sous-commande `perturbed --config configs/cleaner_config.yaml --sigma S` : elle mesure `haze_stats` sur les vrais nuages `eval` perturbés à niveau fixe, pour la calibration.
    - Test : `test_score_with_zero_cleaner_equals_raw`. Avec un `SurfaceCleaner` à zéro, `cleaned` doit être égal à `raw`.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_validate_reports_each_pass_count(tmp_path):     # tiny npz: plane real, noisy gen
    out = validate(SurfaceCleaner(k=8, hidden=16), write_val(tmp_path), passes=[1, 2])
    assert set(out) == {1, 2} and 0 <= out[1]["out>0.05"] <= 1

def test_train_cleaner_runs_one_epoch_and_resumes(tmp_path):   # points-only shard fixture, CPU, epoch_samples 8
    run_main(tmp_path, epochs=1); run_main(tmp_path, epochs=2, resume=True)
    assert sorted(os.listdir(tmp_path / "ckpt")) == ["model_epoch_001.pt", "model_epoch_002.pt"]
```
`run_main` appelle `main()` avec `sys.argv` patché et une config temporaire (`device: cpu`, `k: 8`, `hidden: 16`, `densities: [256]`, `queries: 64`).

- [ ] **Step 2 : lancer et constater l'échec** — `pytest tests/test_train_cleaner.py -v`. Attendu : échec à l'import.
- [ ] **Step 3 : écrire `scripts/train_cleaner.py` et la config** (structure de `scripts/train_head.py`).
- [ ] **Step 4 : relancer les tests** → 3 réussis (avec `test_score_with_zero_cleaner_equals_raw`), et la suite complète reste verte. Commit : `feat: cleaner training script with time budget and validation`.
- [ ] **Step 5 : calibrer la loi de perturbation.** Lancer `measure_haze.py perturbed --sigma S` pour S ∈ {0.02, 0.035, 0.05, 0.07}, et comparer à la ligne brute de la Task 1 (`prec_med` 0.035, `prec_p90` ≈ 0.09, `out>0.05` 35 %).
  - Attendu : un σ de l'intervalle [`sigma_min`, `sigma_max`] reproduit la médiane à ±20 % près et le p90 à ±30 % près.
  - Sinon, ajuster `sigma_max`, `tail_fraction` ou `tail_scale`.
  - Consigner `Ruling:` avec les valeurs retenues et le tableau mesuré.
- [ ] **Step 6 : essai de fumée local.** `train_cleaner.py --max-shards 2 --epochs 1 --checkpoint-dir checkpoints/cleaner_smoke` avec `epoch_samples` ramené à 200.
  - Attendu : perte finie, mémoire GPU < 7 Go.
  - Mesurer et consigner les échantillons par seconde, qui servent à dimensionner `epoch_samples` pour Kaggle.
- [ ] **Step 7 : essai court (≤ 1 h, GPU, arrière-plan).** `train_cleaner.py --max-minutes 55 --checkpoint-dir checkpoints/cleaner_trial`.
  - Ensuite, `score --generated data/cache/haze/eval_8192.npz --cleaner <dernier> --passes P`, où P est le meilleur nombre de passes en validation, et `--plate docs/axl/plate_cleaner_trial.png`.
- [ ] **Step 8 : décision d'arrêt tôt.**
  - Si `cleaned["out>0.05"]` ≥ 0.25 : **STOP**. Écrire la section de `docs/resultats.md` (chiffres, planche), committer, et rapporter à l'utilisateur que la règle déclenche le plan B. Le reste du plan n'est pas exécuté.
  - Sinon, écrire la section, committer (`docs: cleaner short trial`), puis passer à la Task 5.

### Task 5 : export réduit et outillage Kaggle

**Files :**
- Create : `scripts/export_surfaces.py`, `scripts/kaggle_job.py`, `kaggle/kernel.py`
- Modify : `requirements.txt` (ajouter `kaggle`, à la version installée), `.gitignore` (`build/`)
- Test : `tests/test_kaggle_job.py`

**Interfaces :**
- Consumes : `SurfaceDataset` (Task 2) et `scripts/train_cleaner.py` (Task 4).
- Produces :
  - `export_surfaces(cache_dir: str, out_dir: str, splits=("train",)) -> int`. Il écrit, par shard, un `rg*.npz` non compressé qui ne contient que `points`, `point_offsets`, `uuids` et `groups`, et renvoie le nombre d'octets écrits. CLI par défaut : `--out build/kaggle/axl-surfaces`. On ajoute un `dataset-metadata.json` avec `id: MissawB/axl-surfaces`, `title: axl-surfaces` et `licenses: [{"name": "other"}]`.
  - `make_bundle(out_dir: str, extra_files: dict[str, str]) -> list[str]`. Il appelle `git archive HEAD` sur `models/`, `data/`, `pipeline/`, `scripts/`, `configs/`, `kaggle/` et `requirements.txt`, puis copie les `extra_files` : le fichier de validation `val_8192.npz` et, s'il existe, le checkpoint de reprise. Il écrit `dataset-metadata.json` avec `id: MissawB/creature-cleaner-code`.
  - `kernel_metadata(minutes: int) -> dict`. Il renvoie `id: MissawB/creature-cleaner-train`, `code_file: kernel.py`, `language: python`, `kernel_type: script`, `is_private: true`, `enable_gpu: true`, `enable_internet: false`, `dataset_sources: [MissawB/axl-surfaces, MissawB/creature-cleaner-code]`. Il est écrit avec `kernel.py` dans `build/kaggle/kernel/`. `minutes` est injecté dans `kernel.py`.
  - `kaggle/kernel.py` :
    - copie le code vers `/kaggle/working/code` ;
    - place le checkpoint de reprise dans `/kaggle/working/checkpoints` ;
    - choisit `mixed_precision: bf16` si `torch.cuda.is_bf16_supported()`, sinon `"no"` ;
    - affiche le nom du GPU et la version de torch ;
    - lance `train_cleaner.py --resume --cache-dir /kaggle/input/axl-surfaces --checkpoint-dir /kaggle/working/checkpoints --val-path <bundle>/val_8192.npz --max-minutes <minutes>`.
  - Sous-commandes CLI de `kaggle_job.py` : `export`, `bundle [--resume CKPT]`, `kernel --minutes M`. Aucune ne fait d'envoi : elles préparent les dossiers et affichent les tailles.

- [ ] **Step 1 : écrire les tests qui échouent**

```python
def test_reduced_export_reads_like_full_cache(tmp_path):
    full = write_full_shard(tmp_path / "full")            # axl_fixtures-style shard with skin keys
    export_surfaces(full, tmp_path / "red")
    keys = set(np.load(next((tmp_path / "red" / "train").glob("rg*.npz"))).files)
    assert keys == {"points", "point_offsets", "uuids", "groups"}
    a, b = (SurfaceDataset(d, "train", num_points=64, augment=False) for d in (full, tmp_path / "red"))
    np.random.seed(0); pa = a[0]["points"]; np.random.seed(0)
    assert torch.equal(pa, b[0]["points"])

def test_bundle_contains_only_code_and_given_files(tmp_path):
    files = make_bundle(tmp_path, {"val_8192.npz": str(write_val(tmp_path))})
    assert "scripts/train_cleaner.py" in files and "val_8192.npz" in files
    assert not any(f.startswith(("data/cache", "checkpoints", "build")) or "kaggle.json" in f for f in files)

def test_kernel_metadata_is_private_gpu_offline():
    m = kernel_metadata(690)
    assert m["is_private"] and m["enable_gpu"] and not m["enable_internet"]
    assert m["dataset_sources"] == ["MissawB/axl-surfaces", "MissawB/creature-cleaner-code"]
```

- [ ] **Step 2 : lancer et constater l'échec** — `pytest tests/test_kaggle_job.py -v`. Attendu : échec à l'import.
- [ ] **Step 3 : implémenter**. Installer le paquet `kaggle` dans `.venv` (`.venv\Scripts\python.exe -m pip install kaggle`) et l'ajouter à `requirements.txt`.
- [ ] **Step 4 : relancer** → 3 réussis, et la suite complète reste verte. Commit : `feat: reduced surface export and Kaggle job tooling`.
- [ ] **Step 5 : préparer, sans envoyer.** Lancer `kaggle_job.py export` puis `kaggle_job.py bundle`, et noter les tailles exactes.
- [ ] **Step 6 : STOP, accord de l'utilisateur.** Lui annoncer les deux jeux de données privés et leurs tailles exactes. Après son accord :
  - `kaggle datasets create -p build/kaggle/axl-surfaces --dir-mode zip`, privé par défaut, sans `--public` ;
  - puis la même commande pour le code.
- [ ] **Step 7 : noyau de fumée** (`kernel --minutes 10`, `kaggle kernels push -p build/kaggle/kernel`).
  - Attendu : le journal (`kaggle kernels output`) affiche le GPU, une époque réduite et un checkpoint.
  - Si le GPU attribué n'est pas supporté par le torch de Kaggle (cas connu de la P100), consigner un `Ruling:`. La parade est de demander une T4 dans les métadonnées (`machine_shape`) ou de fixer une version de torch.
  - Mesurer les échantillons par seconde, puis fixer `num_epochs × epoch_samples` pour tenir dans 27 h, avec une marge sur les 30 h. Consigner `Ruling:` et committer la config.

### Task 6 : entraînement long sur Kaggle (≤ 30 h)

**Files :** aucun fichier de code. Le ledger tient le décompte des heures.

- [ ] **Step 1 : session 1.** Lancer `kernel --minutes 690`, puis `kaggle kernels push`.
  - Pour l'attente, surveiller `kaggle kernels status MissawB/creature-cleaner-train` toutes les 20 min, en arrière-plan.
  - À la fin, récupérer le résultat avec `kaggle kernels output MissawB/creature-cleaner-train -p checkpoints/cleaner_v1`.
  - Consigner dans le ledger les heures consommées et la validation par époque.
- [ ] **Step 2 : sessions suivantes**, tant que le cumul reste sous 30 h et que les époques ne sont pas terminées.
  - Lancer `bundle --resume <dernier checkpoint>`, puis `kaggle datasets version -p build/kaggle/code -m "resume"`.
  - L'accord de la Task 5 couvre ces nouvelles versions du même jeu de code privé, qui ne contiennent qu'un checkpoint de quelques Mo en plus. Le dire à l'utilisateur à chaque envoi.
  - Pousser ensuite le noyau.
- [ ] **Step 3 : arrêt.** S'arrêter quand toutes les époques sont faites ou que le budget de 30 h est atteint. Retenir le checkpoint qui a le meilleur `out>0.05` en validation, sous la contrainte d'une couverture p90 en validation ≤ celle du brut, avec son nombre de passes. Consigner `Ruling:`.

### Task 7 : évaluation finale, têtes, rapport et décision

**Files :**
- Modify : `scripts/evaluate_head.py` (option `--cleaner CKPT --passes K`, qui nettoie le nuage « passe visage » dans le repère de la créature avant `head_gap`)
- Test : `tests/test_evaluate_head.py` (`test_cleaner_option_keeps_head_cloud_shape`)
- Modify : `docs/resultats.md`, mémoire `creatures-all-species.md`

- [ ] **Step 1 : test** — `test_cleaner_option_keeps_head_cloud_shape`. Avec un `SurfaceCleaner` à zéro, le nuage nettoyé est identique à l'entrée et garde sa forme (N, 3). Constater l'échec, implémenter, constater le succès, committer (`feat: cleaner option in head evaluation`).
- [ ] **Step 2 : chiffres principaux.** Lancer `score` sur `eval_8192` et `eval_2048`, avec le checkpoint et les passes retenus, et `--plate docs/axl/plate_cleaner.png` (pour 8192).
  - Comparer aux buts : < 10 % ; couverture ≤ référence ; à 2048 points, ni flou ni couverture ne doivent être pires qu'à 8192 en relatif au brut.
  - Noter les ms par créature à 8192 et à 2048.
- [ ] **Step 3 : codes mélangés.** `score --generated data/cache/haze/mixed_8192.npz --plate docs/axl/plate_cleaner_mixed.png`. C'est un contrôle à l'œil : rien d'aggravé, et pas de partie effacée.
- [ ] **Step 4 : têtes (secondaire).** Lancer `evaluate_head.py --checkpoint checkpoints/head_trial3/<dernier> --cleaner ... --passes P`, et consigner l'écart dans la tête, avec ou sans nettoyeur. La référence est 0.0235.
- [ ] **Step 5 : export ONNX** du nettoyeur retenu (`export_cleaner` vers `bench/webgpu/cleaner.onnx`, git-ignoré) et vérification de parité. Noter la taille du fichier.
- [ ] **Step 6 : rapport.** Ajouter une section « Nettoyeur de surface » à `docs/resultats.md` :
  - le tableau brut / nettoyé / parfait à 8192 et à 2048 ;
  - les planches ;
  - les têtes ;
  - le temps par créature ;
  - les heures Kaggle consommées ;
  - les rulings importants.
  Mettre à jour la mémoire, puis committer (`docs: surface cleaner results`).
- [ ] **Step 7 : décision, à l'utilisateur.** Lui montrer la planche.
  - Chiffres et planche passent tous les deux : succès.
  - Un seul des deux passe : il tranche.
  - Aucun ne passe : plan B (nouveau document de conception, hors de ce plan).
