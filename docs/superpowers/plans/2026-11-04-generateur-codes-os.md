# Générateur de codes d'os : plan de mise en œuvre

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal :** dire si un flow matching peut générer, à partir d'un squelette étendu et d'un code de forme, les codes de l'auto-encodeur de champs, de façon qu'on devine d'où vient chaque créature ou chimère.

**Architecture :** l'auto-encodeur (essai 14) et `refine_codes` fabriquent des cibles par créature, sauvegardées. Un `BoneCodeFlow` apprend ces cibles, jeton par jeton (un code et 16 ancres par os). Ses sorties passent par `BoneFieldAE.decode` et `field_surface`, comme toute l'évaluation existante. Tout le GPU tourne sur Kaggle via un noyau générique.

**Tech Stack :** PyTorch, `.venv` local (CPU pour les tests), CLI Kaggle, T4 fp16.

**Spec :** `docs/superpowers/specs/2026-11-04-generateur-codes-os-design.md`

## Global Constraints

- Tout le travail GPU sur Kaggle ; en local, seulement du CPU (tests, rescorage, préparation des envois). Lancer les tests avec `CUDA_VISIBLE_DEVICES=` pour ne pas toucher la carte.
- Python du `.venv` uniquement ; pas de contournement SSL.
- Tout envoi de **données** vers Kaggle est confirmé par l'utilisateur avant l'envoi, avec sa taille. Le paquet de code (environ 0,2 Mo) et les checkpoints qu'il transporte sont annoncés.
- Quota de 30 h par semaine et 690 min par session : relever les heures consommées dans le journal `.superpowers/sdd/2026-10-30-champs-par-os/progress.md` avant chaque lancement.
- Envois CLI avec chemins absolus Windows (`Resolve-Path` en PowerShell) ; attendre que `kaggle datasets files` montre la nouvelle taille avant `kernels push`.
- Messages à l'utilisateur en français ; code et commentaires en anglais, style du dépôt ; commits terminés par `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Un échec d'une règle d'arrêt (Tâches 1 et 5) arrête le plan : on rapporte et on en reparle.

## Review Focus

- Créature à plus d'os que toutes celles de l'entraînement (chimère à 282 os) : le générateur doit tourner, sans limite codée en dur. Test en Tâche 4.
- Os sans aucun point, donc sans ancre remplie (0,3 %) : cibles et échantillons finis, décodage inchangé ou presque. Test en Tâche 3.
- Même bruit, autre composition de batch ou de padding : même créature, car l'utilisateur veut un tirage fixe. Test en Tâche 4.
- Parent absent sur l'os le plus proche d'une requête dans le mélange direct : ce parent ne compte pas, pas de division par zéro. Test en Tâche 2.
- Session Kaggle coupée pendant le calcul des cibles : reprise sans refaire ni corrompre les fragments finis. Test en Tâche 3.

---

### Tâche 1 : noyau GPU générique et évaluation de l'essai 14

**Files :**
- Create: `scripts/kaggle_run_kernel.py`
- Modify: `scripts/kaggle_job.py`
- Test: `tests/test_kaggle_job.py`

**Interfaces :**
- Produces: noyau privé `missawb/creature-gpu-run` ; jeu privé `missawb/axl-fields-eval` ; `scripts/kaggle_job.py run --command "<script> <args>" [--command ...] [--minutes N]` ; `kaggle_run_kernel.prepare(input_root, work) -> code_dir`, qui crée sous `code_dir/data/cache/` les chemins relatifs attendus par les scripts : `axl/train`, `axl/test`, `axl/train_appendages.npz`, `axl/test_appendages.npz`, `axl_fields_shell/train`, `axl_fields_shell/test`, `haze/`, et, s'il existe, `axl_code_targets/`. Les checkpoints voyagent dans le paquet de code (`resume/` → `code_dir/checkpoints/<nom>/`).
- Les sorties de chaque commande vont dans `/kaggle/working/out`, en plus du journal.

- [ ] **Step 1 : test** `test_run_kernel_links_the_relative_paths_of_the_scripts` (jeu factice sous `tmp_path`, comme `test_fields_kernel_prepares_both_caches`) : tous les chemins ci-dessus existent après `prepare`, et `train/rg0000.npz` du cache de champs vient de `fields_rg0000.npz`. Test `test_run_metadata_mounts_the_eval_dataset` : `dataset_sources` contient `missawb/axl-fields-eval`, et `is_private`.
- [ ] **Step 2 :** lancer, vérifier l'échec.
- [ ] **Step 3 :** écrire le noyau (`COMMANDS = []`, `MINUTES = 690` remplacés par `write_kernel`) et `kaggle_job.py run` / `eval-export`. `eval-export` lie dans `build/kaggle/axl-fields-eval` : les fragments `data/cache/axl/test/rg*.npz` préfixés `test_`, `test_appendages.npz`, les fragments de champs test préfixés `fields_test_`, `kaggle058_{val,eval}_8192.npz`, `fields_trial4_{val,eval}.npz`.
- [ ] **Step 4 :** lancer les tests, vérifier le succès. Commit.
- [ ] **Step 5 : confirmer l'envoi** du jeu d'évaluation avec sa taille (environ 0,3 Go attendu), puis l'envoyer.
- [ ] **Step 6 :** à la fin de l'essai 14 (surveillance déjà en place, `checkpoints/fields_trial14/model_epoch_080.pt`), vérifier dans `trial14.log` la ligne `3682 train creatures`. Lancer dans une seule session Kaggle, pour `--set val` puis `--set eval`, `eval_fields.py --config configs/fields_trial14.yaml` avec `--ceiling data/cache/haze/fields_trial4_<set>.npz`, une fois sans affinage, une fois avec `--refine 50 --refine-prior 1.0`, avec `--out` et `--plate` dans `/kaggle/working/out`. Environ 2 h.
- [ ] **Step 7 : règle d'arrêt.** Rescorer localement (`score_saved_fields.py`). L'essai 14 devient la référence si, sur `--set eval` et avec codes affinés : out>0.02 < 0.25, lost < 0.18, lost_far ≤ 0.2606, **et** si l'utilisateur juge la planche au niveau de `trial13_eval_refine.png`. Comparer aussi l'encodeur seul à l'essai 13 (0.316 / 0.030 / 0.174 / 0.212). Consigner dans le journal. Sinon, s'arrêter et en reparler.

### Tâche 2 : étape 0, mélange direct des champs (prototype, référence)

**Files :**
- Create: `pipeline/field_blend.py`, `scripts/field_blend_plates.py`
- Test: `tests/test_field_blend.py`

**Interfaces :**
- Consumes: `data.axl.chimera_n.fuse_n`, `union_skeleton`, `parts_of` ; `field_surface` ; `refine_codes` ; `COUPLES` de `scripts/chimera_plates.py`.
- Produces: `warp_to_parent(query, child_joints, child_parents, parent_pos) -> (warped (Q,3), bone (Q,))` ; `blended_logit(logit_fns, query, child, union) -> (Q,)`.

**Algorithme (non déterminé par les signatures).** Une requête prend l'os de l'enfant le plus proche, de paramètre `t` sur le segment. Dans chaque parent actif sur cet os (`union.role[i, k] != ABSENT`), elle se place au même `t` sur le segment `union.pos[i, parent(k)] → union.pos[i, k]`, avec son décalage au segment tourné de la direction de l'enfant vers celle du parent, sans changement d'échelle : un parent garde l'épaisseur de ses membres. Le champ est la moyenne des logits de ces parents, pondérée par `child.weights[child.part[k]]` renormalisés sur les parents actifs. Cette lecture dans le squelette propre du parent évite d'avoir à donner un code aux articulations virtuelles.

- [ ] **Step 1 : tests.** `test_warp_is_identity_when_child_equals_parent` ; `test_warp_keeps_the_offset_length` ; `test_single_parent_blend_equals_its_field` ; `test_absent_parent_does_not_count` : deux parents, le second `ABSENT` sur l'os le plus proche → résultat égal au champ du premier, et fini.
- [ ] **Step 2 :** lancer, vérifier l'échec. **Step 3 :** implémenter. **Step 4 :** vérifier le succès. Commit.
- [ ] **Step 5 :** écrire `field_blend_plates.py`. Parents : les couples de `COUPLES` dont les deux créatures ont une entrée de champs, complétés par des couples d'animaux et d'humanoïdes de l'ensemble de validation jusqu'à 6, et 3 recettes de 3 parents. Codes des parents affinés (50 pas, pénalité 1.0). Poids `(1.0, 0.8, 0.5, 0.2, 0.0)` à résolution 256. Sortie : planche parents + enfants, et `perceived_shares` de `chimera_n_plates`.
- [ ] **Step 6 :** lancer sur Kaggle via `kaggle_job.py run` (checkpoint dans le paquet de code ; moins de 1 h attendue). Montrer la planche à l'utilisateur. **Si elle est déjà convaincante, en reparler avant la Tâche 3.**

### Tâche 3 : cibles (codes affinés sauvegardés)

**Files :**
- Create: `scripts/build_code_targets.py`, `data/axl/code_targets.py`
- Test: `tests/test_code_targets.py`

**Interfaces :**
- Consumes: `BoneFieldAE.encode`, `refine_codes(model, codes, joints, parents, joint_mask, query, occ, steps, prior=)`.
- Produces: `fill_empty_anchors(position (J,A,3), latents (J,A,D)) -> (position, latents)` ; fragments `data/cache/axl_code_targets/<split>/rgNNNN.npz` de clés `uuids`, `joint_offsets`, `codes` (float16), `positions`, `latents`, écrits en `.tmp.npz` puis renommés ; `load_targets(dir, split) -> {uuid: {codes (J,C), positions (J,A,3), latents (J,A,D)}}` ; CLI `build_code_targets.py --config --checkpoint --split --out [--limit N] [--max-minutes M]`.
- Graine de l'encodeur : `np.random.seed` dérivé de l'index de fragment et de ligne, pour que le tirage soit rejouable.

- [ ] **Step 1 : tests.** `test_fill_repeats_the_filled_anchors_of_the_joint` (aucune position `FAR_ANCHOR` ne reste, les ancres remplies ne bougent pas, finies pour un os à 0 ancre : position nulle, latents nuls) ; `test_filled_targets_decode_almost_like_the_originals` : modèle jouet, signe du logit identique sur ≥ 99 % de 2 048 requêtes ; `test_targets_round_trip` ; `test_build_resumes_without_redoing_finished_shards` : un fragment déjà écrit garde sa date, un `.tmp.npz` orphelin est ignoré et refait.
- [ ] **Step 2 :** lancer, vérifier l'échec. **Step 3 :** implémenter. **Step 4 :** vérifier le succès. Commit.
- [ ] **Step 5 :** sur Kaggle, `--limit 100` : relever le temps par créature et, sur ces 100, la part de signes inchangés après remplissage (règle : ≥ 99 % en médiane, sinon revoir le remplissage). Si le temps projeté dépasse 690 min, grouper les créatures ou répartir sur deux sessions avec `--max-minutes`.
- [ ] **Step 6 :** calculer `train` et `test` sur Kaggle (environ 8 h). Récupérer les sorties, puis **confirmer l'envoi** de `missawb/axl-code-targets` (environ 0,5 Go) et l'envoyer. Ajouter le jeu aux sources du noyau `creature-gpu-run`.

### Tâche 4 : modèle et données

**Files :**
- Create: `models/bone_code_flow.py`, `data/axl/code_dataset.py`, `scripts/train_code_flow.py`, `configs/code_flow_overfit.yaml`, `configs/code_flow.yaml`
- Test: `tests/test_bone_code_flow.py`

**Interfaces :**
- Consumes: `SkeletonGraphEncoder(joints, parents, presence, joint_mask) -> (tokens, global)` ; `ShapeEncoder(points) -> (mu, logvar)` : **seul `mu` sert**, `z` est déterministe ; `load_targets` ; `AXLDataset.encoder_cloud`.
- Produces :
  - `normalize_stats(targets) -> dict` : moyenne et écart-type par dimension de codes, positions et latents, stockés en buffers ;
  - `BoneCodeDenoiser(hidden=256, layers=6, heads=8, anchors=16, code_dim=128, anchor_dim=64, z_dim=64).forward(codes_t, positions_t, latents_t, t, joints, parents, presence, joint_mask, z) -> (v_codes, v_positions, v_latents)` ;
  - `BoneCodeFlow.loss(batch) -> Tensor` ; `BoneCodeFlow.sample(joints, parents, presence, joint_mask, z, seed: int, steps=50) -> (codes, (positions, latents))`, directement lisible par `BoneFieldAE.decode` ; `BoneCodeFlow.encode(points) -> z` ;
  - `CodeDataset(cache_dir, targets_dir, split, uuids=None)`, `collate_codes` ;
  - clé de config `z_dropout: 0.1` : `z` remplacé par un jeton nul appris, qui donne le contrôle « sans z » du §7 **sans deuxième entraînement**. `z=None` à l'échantillonnage utilise ce jeton.

**Architecture retenue.** Chaque bloc fait une attention entre les 17 jetons d'un os, puis une attention entre os sur leur jeton de code, avec l'AdaLN sur `t + z` comme dans `CreatureDiT` (avec `LayerNorm` de la condition : sans elle, les entraînements de l'étape 2a s'effondraient). Le rang d'ancre est un embedding appris, et le jeton d'os de `SkeletonGraphEncoder` s'ajoute à ses 17 jetons. Appariement bruit-cible indépendant, intégration d'Euler. Le bruit de `sample` est tiré **par os et par rang** à partir de `seed` et de l'index de l'os, pour qu'il ne dépende ni du padding ni du batch.

- [ ] **Step 1 : tests.** `test_loss_is_finite_and_padded_joints_do_not_count` ; `test_sample_is_decodable` : `BoneFieldAE.decode` rend des logits finis ; `test_same_seed_same_creature_across_padding_and_batch` ; `test_different_seed_differs` ; `test_runs_past_the_largest_training_rig` : 282 os, sur CPU, sans erreur ; `test_null_z_when_none` ; `test_overfits_one_creature` : un jouet de 3 os, 300 pas sur CPU, perte divisée par au moins 5.
- [ ] **Step 2 :** lancer, vérifier l'échec. **Step 3 :** implémenter modèle et jeu de données, puis `train_code_flow.py` sur le patron de `train_fields.py` (`--resume`, `--max-minutes`, `--mixed-precision`, `training.micro_batch`, checkpoint par époque). **Step 4 :** vérifier le succès. Commit.

### Tâche 5 : score de reconnaissance et surapprentissage de 100 créatures

**Files :**
- Create: `pipeline/recognition.py`, `scripts/eval_code_flow.py`
- Test: `tests/test_recognition.py`

**Interfaces :**
- Consumes: `field_surface`, `score_creature`, `summarize`, `_plate` de `scripts/eval_fields.py` ; `BoneCodeFlow.sample` ; le modèle de champs de la référence.
- Produces: `recognition(generated: list, real: list, groups: list, points=2048) -> {"top1", "top1_same_group"}` (Chamfer symétrique ; une créature sans surface compte comme un échec) ; `eval_code_flow.py --config --checkpoint --fields-config --fields-checkpoint --set {val,eval,overfit} [--no-z] [--draws N] --out --plate`.

- [ ] **Step 1 : tests.** `test_identical_clouds_are_recognized` (top1 = 1) ; `test_shuffled_clouds_are_not` ; `test_same_group_is_harder` : un cas construit où `top1` réussit et `top1_same_group` échoue ; `test_missing_surface_counts_as_a_miss`.
- [ ] **Step 2 :** lancer, vérifier l'échec. **Step 3 :** implémenter. **Step 4 :** vérifier le succès. Commit.
- [ ] **Step 5 :** `configs/code_flow_overfit.yaml` : 100 créatures, dont 50 animaux et 10 à plus de 75 os (liste de uuids tirée à graine fixe et écrite dans la config). Lancer sur Kaggle, jusqu'à plateau de la perte, 3 h au plus.
- [ ] **Step 6 : règle d'arrêt.** Sur ces 100 créatures, échantillons décodés : `lost` à moins de 1,5 fois celui de leurs cibles, et `top1` ≥ 95 %. **Sinon, s'arrêter** : rapporter et revoir les cibles avec l'utilisateur.

### Tâche 6 : entraînement complet et verdict de reconstruction

**Files :**
- Modify: `configs/code_flow.yaml`

- [ ] **Step 1 :** régler époques et `micro_batch` à partir des mesures de la Tâche 5, pour tenir dans une session de 690 min. Relever le quota restant. Lancer sur Kaggle (`--resume` si deux sessions sont nécessaires).
- [ ] **Step 2 :** `eval_code_flow.py --set val`, avec et sans `z`, 2 tirages. Calculer `recognition` pour les quatre références du §7 : `appendage_v1`, auto-encodeur, générateur, générateur sans `z`, en `top1` et `top1_same_group`.
- [ ] **Step 3 :** rapporter à l'utilisateur la planche réel / `appendage_v1` / auto-encodeur / généré ×2 et les scores. Buts de la spec : reconnaissance au moins égale à `appendage_v1` et nettement au-dessus de « sans `z` » ; surface meilleure sur `out>0.05` et `lost`, sans recul sur `lost_far` ; deux tirages visiblement différents mais la même créature. **L'utilisateur tranche.**
- [ ] **Step 4 :** une fois les réglages arrêtés, relever les mêmes mesures sur `--set eval`, une seule fois.

### Tâche 7 : chimères générées

**Files :**
- Create: `scripts/code_flow_chimera_plates.py`
- Test: `tests/test_code_flow_chimera.py`

**Interfaces :**
- Consumes: `fuse_n`, `faded_cloud`, `blend_codes_n`, `perceived_shares`, `Recipe` ; `BoneCodeFlow.sample`, `BoneCodeFlow.encode`.

- [ ] **Step 1 : test** `test_child_z_blends_codes_read_on_faded_clouds` : modèle jouet, deux parents, poids 1/0 → `z` de l'enfant égal à celui du premier parent lu sur son nuage entier ; `test_child_sample_runs_with_presence`.
- [ ] **Step 2 :** lancer, vérifier l'échec. **Step 3 :** implémenter, avec les mêmes recettes que la Tâche 2 et 4 tirages. **Step 4 :** vérifier le succès. Commit.
- [ ] **Step 5 :** lancer sur Kaggle. Rapporter la planche parents + enfants à côté du mélange direct, et la corrélation poids / part perçue, comparée à 0.89. **L'utilisateur tranche :** devine-t-on les parents ? Le générateur apporte-t-il quelque chose par rapport au mélange direct ?
- [ ] **Step 6 :** consigner le verdict dans le journal et la mémoire, et mettre à jour `reports/Bilan auto-encodeur champs par os.md`.
