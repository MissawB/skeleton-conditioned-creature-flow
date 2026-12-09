# Régénération de la tête seule (SDEdit masqué) : plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal :** redessiner seulement la tête d'une chimère issue de la fusion directe avec `appendage_v1`, le corps restant identique, puis mesurer combien de têtes sortent d'un seul morceau.

**Architecture :**
- `CreatureFlowMatching.sample` reçoit un masque `regenerate`. Les points hors masque suivent leur chemin connu `(1 − t)·bruit + t·départ`, et seuls les points masqués suivent la vitesse du modèle.
- Le masque vient de la zone de tête existante (`pipeline/head_measure`), élargie d'une bande au cou.
- `scripts/head_plates.py` mesure la nouvelle méthode à côté de la fusion directe, sur les 14 couples relus.

**Tech Stack :** PyTorch, NumPy, SciPy (`cKDTree`), pytest, Kaggle (`scripts/kaggle_job.py run`).

**Spec :** `docs/superpowers/specs/2026-12-09-tete-regeneree-design.md`

## Global Constraints

- **Calcul :**
  - Tout le travail GPU se fait sur Kaggle. En local, on ne fait que du CPU.
  - Tests avec `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest …`.
- **Kaggle :**
  - Tout envoi de **données** vers Kaggle est confirmé par l'utilisateur avant l'envoi, avec sa taille. Le paquet de code et les checkpoints qu'il transporte sont annoncés.
  - Quota de 30 h par semaine et de 690 min par session. Relever les heures consommées avant chaque lancement.
- **Environnement :** Python du `.venv` uniquement, sans contournement SSL.
- **Corps inchangé :** hors du masque, le nuage rendu est **exactement** le nuage de départ (`torch.equal`, pas `allclose`).
- **Sans masque, rien ne change :** `sample` se comporte comme aujourd'hui (le test `test_sample_from_a_start_cloud_runs_only_the_steps_after_t0` reste vert).
- **Modèle de corps :** `checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt` (`appendage_v1`), avec `configs/appendage_config.yaml`.
- **Balayage :** t0 ∈ {0,1 ; 0,2 ; 0,3 ; 0,5} ; bande au cou ∈ {0 ; 0,03} (unités de données). La valeur 0,03 est mon choix, la spec le laisse au constructeur.
- **Règle d'arrêt :** réussite si le meilleur réglage donne au moins 35/70 têtes d'un seul morceau, une corrélation poids / part d'au moins 0,90, et une planche jugée mieux soudée par l'utilisateur. Sinon, on s'arrête et on en reparle.

## Review Focus

1. **Une chimère sans zone de tête** (`head_zone` vide, ou `head_row` qui rend None) : le masque est vide, l'enfant régénéré est le départ, et la mesure est notée `missing` sans planter. Testé en Task 2 (masque vide) et en Task 1 (masque vide → départ).
2. **Une très petite tête** (l'oiseau du chien × oiseau, 581 points) : le masque n'a que quelques dizaines de points sur 8192. L'échantillonnage doit marcher quand même. Testé en Task 1 avec un masque d'un seul point.
3. **Un tirage reproductible :** la même graine donne la même tête, sinon la comparaison entre réglages ne vaut rien. Testé en Task 1.
4. **Le masque sur un autre appareil ou dans un autre type** que le nuage (bool CPU contre tenseur CUDA, ndarray numpy) : `regenerated_child` le convertit. Testé en Task 3 (ndarray → tenseur bool (1, N)).
5. **Une bande qui avale le corps :** la bande au cou ne doit prendre que des points proches de la tête, jamais une patte lointaine. Testé en Task 2.

---

### Task 1 : échantillonnage masqué

**Files :**
- Modify: `models/creature_flow.py` (`CreatureFlowMatching.sample`, l. 93 à 125)
- Test: `tests/test_creature_flow.py`

**Interfaces :**
- Produces: `CreatureFlowMatching.sample(..., start=None, t0=0.0, regenerate: Optional[torch.Tensor] = None)`, où `regenerate` est un tenseur bool (B, N) aligné sur `start`. Vrai veut dire « redessiné ». Le retour est inchangé : `(trajectory, x)`.

- [ ] **Step 1 : écrire les tests qui échouent** dans `tests/test_creature_flow.py`, avec `_flow()` et le squelette à 2 articulations du test voisin.

```python
def test_masked_sample_keeps_unmasked_points_exactly_at_the_start():
    # vitesse aléatoire non nulle : seuls les points masqués bougent
    fm = _flow(); fm.model.dit.forward = lambda x, t, *a, **k: torch.ones_like(x)
    start = torch.rand(1, 64, 3); keep = torch.zeros(1, 64, dtype=torch.bool); keep[0, :5] = True
    out = fm.sample(joints, parents, presence, mask, num_steps=10, start=start, t0=0.3, regenerate=keep,
                    generator=torch.Generator().manual_seed(0))[1]
    assert torch.equal(out[~keep], start[~keep])
    assert not torch.allclose(out[keep], start[keep])

def test_masked_sample_feeds_unmasked_points_on_their_path_at_each_step():
    # le dit reçoit, au pas t, les points hors masque à (1 - t)·bruit + t·départ (en unités du modèle, × data_scale)
    ...  # capturer x à chaque appel ; pour t = 0.5 : x[~keep] / s == 0.5 * bruit_apparié[~keep] + 0.5 * start[~keep] (atol 1e-5)

def test_empty_mask_returns_the_start_and_full_mask_equals_plain_sdedit():
    # masque vide -> torch.equal(out, start) ; masque plein -> torch.equal(out, sample(... sans regenerate)), même graine

def test_single_point_mask_runs_and_is_reproducible():
    # un seul point masqué : pas d'erreur ; deux appels de même graine -> torch.equal
```

- [ ] **Step 2 : vérifier qu'ils échouent.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest tests/test_creature_flow.py -k "mask" -v`
  - Attendu : FAIL, avec `unexpected keyword argument 'regenerate'`.

- [ ] **Step 3 : implémenter.**
  - Garder le bruit apparié par OT (`x` après `ot_match`) sous le nom `noise`.
  - Avant chaque appel du dit au pas i, et une dernière fois après la boucle, poser les points hors masque à `(1 − t)·noise + t·x_1` (avec t = i / num_steps, puis t = 1 à la fin), où `x_1` est le départ mis à l'échelle.
  - À la fin, renvoyer `x / s` avec les points hors masque remplacés par `start`, pour que l'égalité soit exacte malgré les arrondis.
  - `regenerate` sans `start` lève `ValueError`.

- [ ] **Step 4 : vérifier.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest tests/test_creature_flow.py -v`
  - Attendu : tous verts, y compris `test_sample_from_a_start_cloud_runs_only_the_steps_after_t0`.

- [ ] **Step 5 : commit.**
  - `git add models/creature_flow.py tests/test_creature_flow.py`
  - `git commit -m "feat: the body model can redraw only the masked points of a start cloud, the others staying on their path"`

### Task 2 : masque de tête avec bande au cou

**Files :**
- Modify: `pipeline/head_measure.py` (ajout de `head_mask`, et `head_points` réécrit dessus)
- Test: `tests/test_head_measure.py`

**Interfaces :**
- Produces: `head_mask(cloud: np.ndarray, joints: np.ndarray, parents: np.ndarray, head: np.ndarray, neck_band: float = 0.0) -> np.ndarray`, un tableau bool (N,).
  - **Vrai** pour les points dont l'os le plus proche est un os de tête (règle actuelle de `head_points`).
  - **Avec `neck_band` > 0,** aussi pour les points à moins de `neck_band` d'un de ces points de tête (`cKDTree.query`).
- Produces: `head_points(cloud, joints, parents, head)`, qui vaut `cloud[head_mask(cloud, joints, parents, head)]`. Comportement inchangé.

- [ ] **Step 1 : écrire les tests qui échouent.**

```python
def test_head_mask_without_band_selects_what_head_points_returns():
    # même squelette et nuage que test_head_points_keep_the_points_nearest_to_head_bones
    assert np.array_equal(cloud[head_mask(cloud, joints, parents, head)], head_points(cloud, joints, parents, head))

def test_neck_band_adds_only_points_near_the_head():
    # un point de cou à 0.02 de la tête entre avec neck_band=0.03, un point de patte à 0.5 n'entre jamais
    m0, m = head_mask(..., neck_band=0.0), head_mask(..., neck_band=0.03)
    assert m[neck_idx] and not m0[neck_idx] and not m[paw_idx] and (m0 <= m).all()

def test_head_mask_is_empty_without_head_joints():
    assert not head_mask(cloud, joints, parents, np.zeros(len(joints), bool), neck_band=0.03).any()
```

- [ ] **Step 2 : vérifier qu'ils échouent.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest tests/test_head_measure.py -v`
  - Attendu : FAIL, avec `cannot import name 'head_mask'`.

- [ ] **Step 3 : implémenter `head_mask`.**
  - Réécrire `head_points` dessus.
  - Si la tête est vide, rendre un masque vide sans construire l'arbre.

- [ ] **Step 4 : vérifier.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest tests/test_head_measure.py tests/test_head_plates.py -v`
  - Attendu : tous verts.

- [ ] **Step 5 : commit.**
  - `git commit -m "feat: head mask of a cloud, with an optional band of neck points next to the head"`

### Task 3 : régénération de la tête d'une chimère et sa mesure

**Files :**
- Modify: `scripts/field_blend_plates.py` (`regenerated_child`, l. 38)
- Modify: `scripts/head_plates.py` (arguments, boucle des poids, résumé)
- Test: `tests/test_field_blend_regenerate.py`, `tests/test_head_plates.py`

**Interfaces :**
- Consumes: `sample(..., regenerate=)` (Task 1), `head_mask` (Task 2).
- Produces: `regenerated_child(fm, ds, indices, child, weights, start, t0, seed, device, regenerate: Optional[np.ndarray] = None) -> np.ndarray`.
  - `regenerate` est un tableau bool (N,), transmis à `fm.sample` comme tenseur bool (1, N) sur `device`.
- Produces dans `head_plates.py` : `regenerated_head(fm, body_ds, indices, child, weights, start, head, t0, neck_band, device) -> tuple[np.ndarray, np.ndarray, float]`.
  - Il rend l'enfant régénéré, son masque et `body_moved`, l'écart absolu maximal hors masque entre l'enfant et `start`.
  - Si le masque est vide, il rend `start` sans appeler le modèle.
- Arguments : `--regenerate-head` (t0 séparés par des virgules) et `--neck-band` (défaut `"0,0.03"`).
- Méthode mesurée : `f"sdedit-head {t0:g} band {b:g}"`.
- Chaque mesure porte `body_moved`, et le résumé porte `max_body_moved` pour ces méthodes.

- [ ] **Step 1 : écrire les tests qui échouent.**
  - Dans `test_field_blend_regenerate.py`, ajouter `test_regenerated_child_passes_the_mask_as_a_bool_batch`. Avec le `Flow` factice du test existant, `seen["regenerate"]` doit être un tenseur bool de forme (1, 16), égal au tableau donné. Sans masque, `seen["regenerate"] is None`.
  - Dans `test_head_plates.py`, ajouter `test_regenerated_head_moves_only_the_mask`. Le `Flow` factice rend `start * 2` là où `regenerate` est vrai et `start` ailleurs. Vérifier `body_moved == 0.0`, la forme du masque et son contenu.
  - Ajouter aussi `test_regenerated_head_without_head_returns_the_start_without_sampling` : avec `head` tout faux, le `Flow` ne doit pas être appelé, et on vérifie `np.array_equal(regen, start)`.

- [ ] **Step 2 : vérifier qu'ils échouent.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest tests/test_field_blend_regenerate.py tests/test_head_plates.py -v`
  - Attendu : FAIL.

- [ ] **Step 3 : implémenter.**
  - Dans la boucle des poids de `main`, pour chaque `(t0, b)`, partir du même nuage de 8192 points que le SDEdit global (`cloud[np.random.default_rng(0).choice(len(cloud), 8192, replace=False)]`).
  - Appeler `regenerated_head`, mesurer avec `head_row(regen, …, None)` et enregistrer les points sous `…_sdeditHead{t0:g}b{b:g}`.
  - Ajouter une ligne de planche par réglage, comme `regen_rows`.
  - Le modèle de corps est chargé si `--regenerate` ou `--regenerate-head` est donné.

- [ ] **Step 4 : vérifier.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe -m pytest tests/ -q`
  - Attendu : toute la suite verte. Relever le nombre de tests.

- [ ] **Step 5 : vérification de fumée sur CPU.**
  - Commande : `CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe scripts/head_plates.py --couples 1 --resolution 64 --points 8192 --regenerate-head 0.3 --neck-band 0.03 --out build/local_heads_regen/smoke`
  - Attendu : un `smoke.json` dont le résumé contient `sdedit-head 0.3 band 0.03` avec `max_body_moved` égal à 0.0, et un `smoke.png` avec une ligne de plus.
  - Si c'est trop lent sur CPU, le noter et passer à la Task 4.

- [ ] **Step 6 : commit.**
  - `git commit -m "feat: head plates measure the chimera head redrawn alone by the body model, body checked unchanged"`

### Task 4 : passage Kaggle, lecture et compte rendu

**Files :**
- Modify: `reports/État de l'art fusion des têtes.md` (nouveau §10)
- Modify: `README.md` (paragraphe « Têtes », seulement si le résultat change la méthode par défaut)

**Interfaces :**
- Consumes: `head_plates.py --regenerate-head --neck-band` (Task 3).

- [ ] **Step 1 : préparer le paquet de code comme pour la v11** (`build/kaggle_heads14/code`).
  - Commande : `scripts/kaggle_job.py bundle`, avec les checkpoints `fields_trial14/model_epoch_080.pt` et `kaggle_s2/checkpoints/model_epoch_058.pt`.
  - Annoncer à l'utilisateur la taille du paquet et les heures consommées cette semaine.
  - **N'envoyer aucune donnée sans son accord.**

- [ ] **Step 2 : écrire le noyau.**
  - Commande : `scripts/kaggle_job.py run --minutes 690 --out build/kaggle_heads_regen --command "scripts/head_plates.py --regenerate 0.3 --regenerate-head 0.1,0.2,0.3,0.5 --neck-band 0,0.03 --out /kaggle/working/out/heads_regen/heads"`
  - Lancer après accord. La durée attendue est de 3 h au plus : la fusion directe de 70 enfants plus 9 SDEdit par enfant.

- [ ] **Step 3 : récupérer les sorties** dans `build/kaggle_heads_regen/out/heads_regen/`.
  - Vérifier que `max_body_moved` vaut 0.0 pour toutes les méthodes `sdedit-head`.
  - Sinon, c'est un défaut de la Task 1 : s'arrêter et le corriger.

- [ ] **Step 4 : comparer à la fusion directe et au SDEdit global.**
  - Faire un tableau dans le format du §9 : corrélation, contrôle, écart |part − poids|, biais de la petite tête, grumeaux, têtes d'un seul morceau. Une ligne par réglage.
  - Montrer la planche `heads.png` à l'utilisateur.

- [ ] **Step 5 : appliquer la règle d'arrêt** (Global Constraints) et consigner le résultat en §10 du rapport, avec le commit et la version Kaggle.
  - En cas d'échec, s'arrêter et en reparler.
  - En cas de réussite, demander à l'utilisateur si la régénération de la tête devient la méthode par défaut avant de toucher au README.

- [ ] **Step 6 : commit.**
  - `git commit -m "docs: results of the head redrawn alone by the body model"`
