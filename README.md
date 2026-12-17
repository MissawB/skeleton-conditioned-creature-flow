# 3D Creature Generation via Skeleton-Conditioned Optimal Transport Flow Matching

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Three.js](https://img.shields.io/badge/Three.js-r170-black.svg)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Demo-yellow)](https://huggingface.co/spaces/MissawB/creature-flow-viewer)
[![Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Collection-model%20%C2%B7%20dataset-yellow)](https://huggingface.co/collections/MissawB/skeleton-conditioned-creature-flow-6ad8fe174913aa4ba69dd554)

Générer une créature 3D (nuage de points) **à partir de son seul squelette**, puis composer des **chimères** en greffant des morceaux de squelette d'une espèce sur une autre. Le modèle est un **Flow Matching à transport optimal (OT-FM)** avec un backbone **Point-DiT**, écrit en PyTorch pur.

![Créatures générées à partir de squelettes : vues de profil et de dessus](docs/images/creatures.png)

*Nuages de 2048 points générés en 10 pas d'Euler à partir du squelette seul (en rouge). La dernière colonne est une chimère : corps de lion, cou et tête d'équidé.*

**[Essayer la démo](https://huggingface.co/spaces/MissawB/creature-flow-viewer)** (chapitre I : du bruit au corps ; [chapitre II : chimères](https://huggingface.co/spaces/MissawB/creature-flow-viewer#chimeras)) · **[Méthode et résultats détaillés](docs/resultats.md)**

---

## Idées clés

- **Couplage OT par forme** : pour chaque créature, les 2048 points de bruit sont appariés aux 2048 points de surface (affectation exacte, ou Sinkhorn sur GPU). La cible $x_1 - x_0$ devient presque déterministe (loss de 1.25 à 0.013), la surface s'affine et les trajectoires sont presque droites : **10 pas d'Euler** suffisent.
- **Cross-attention points → squelette avec biais de distance multi-échelle** : chaque tête d'attention a sa propre portée ($\lambda_h = 2 \cdot 2^h$, de 2 à 256), calculée sur une estimation de la forme finale plutôt que sur le bruit. C'est ce qui fait passer la reconnaissance de famille de 40 % à 92 %.
- **Le squelette doit porter l'information** : une famille mal reconnue l'était parce que son squelette ne la distinguait pas. Corriger les données (écartement des pattes, port de tête) a fait plus que n'importe quel changement de modèle.
- **Greffe cinématique** : un sous-arbre du squelette donneur (cou et tête, par exemple) est recollé sur l'hôte, et le modèle génère la chimère d'un seul tenant.

## Résultats

Modèle de 10,4 M de paramètres, 500 quadrupèdes procéduraux (5 familles, squelette de 35 articulations inspiré de SMAL), 180 époques en bf16, **environ 32 min sur une RTX 4060 Laptop**. Évaluation sur des squelettes jamais vus, 200 formes générées contre 200 réelles :

| Mesure | Modèle final | Repère |
|---|---|---|
| Famille reconnue (40 squelettes) | **100 %** | 40 % pour la première version |
| CD vers sa famille | **0.0009** | 0.0007 entre deux vraies formes |
| Écart médian à la surface | **0.0029** | 0.0129 avant OT et mise à l'échelle |
| MMD-CD / COV-CD | **0.00084 / 57 %** | |

Ce qui a compté, dans l'ordre : le biais multi-échelle, des squelettes qui distinguent les familles, la mise à l'échelle des données vers celle du bruit (`data_scale: 4`), un entraînement plus long que ce que la loss laissait croire, puis le couplage OT. Les ablations, ce qui n'a pas marché (Fourier features, modèle élargi, autoguidage, Not-So-OT…) et la lecture du 1-NNA sont dans **[docs/resultats.md](docs/resultats.md)**.

**Limites principales** : les formes sont des cylindres autour d'un squelette paramétrique, pas de vrais animaux, et les 5 familles sont séparées par construction ; le 100 % mesure que le modèle suit le squelette, pas qu'il généralise. La surface générée reste plus diffuse que la vraie (0.0029 contre 0.0004).

## Étape 2 : toutes les espèces et les chimères

L'étape 2 remplace les quadrupèdes procéduraux par **40 000 créatures réelles d'[Articulation-XL2.0](https://huggingface.co/datasets/Seed3D/Articulation-XL2.0)** (animaux, créatures mythiques, personnages, jouets), aux squelettes de topologie libre ([rapport sur les données](docs/axl/report.md)). Le but est une « machine à créatures » : choisir 2 à 4 parents et leurs poids, ou les tirer au hasard, et obtenir une chimère dont les traits **fusionnent** au lieu de former un patchwork.

**Où en est le projet (novembre 2026, branche `feat/bone-fields`)**

| Brique | État | Chiffres clés |
|---|---|---|
| Modèle de corps à squelette libre (`CreatureDiT`, os d'appendices) | utilisable, surface voilée | `appendage_v1` : points perdus loin de la surface 26 % (52 % sans les os d'appendices) |
| Champs d'occupation par os (auto-encodeur, ancres de surface) | référence : essai 14, sur 3 682 créatures | jeu tenu à part : surface hors de 0,02 à 24 % (encodeur) et 15 % (codes affinés) |
| Générateur de codes d'os | échoue sur les créatures jamais vues | points perdus loin 0,615, contre 0,289 pour `appendage_v1` |
| Fusion des squelettes, 2 à N parents | faite | topologie fixe quel que soit le poids ; fusion en 4 à 16 ms |
| Fusion directe des champs sur le squelette fusionné | référence pour les chimères | corrélation poids / part perçue 0,958, parents reconnaissables mais collés |
| Régénération SDEdit (t0 = 0,3) | fond les fragments en un seul corps | corrélation 0,957 ; les parties collées restent collées |

**Appariement des squelettes, pour qu'une chimère n'ait qu'une tête et quatre pattes.** Les chaînes d'os sont appariées région par région : tête, tronc, queue, ailes, membres avant et arrière. Quand les os sont nommés, les noms donnent les régions. Sinon, deux petits réseaux entraînés sur les rigs nommés prennent le relais : un noteur de têtes (`data/axl/region_model.py`) et un classifieur de régions des membres (`data/axl/limb_model.py`). Les chiffres portent sur 300 couples d'animaux du test (`scripts/eval_matching.py`) :

| | Une seule tête | Membres avant | Membres arrière |
|---|---|---|---|
| Os nommés | 293/293 | 366/393 | 436/455 |
| Noms cachés, avant les modèles appris | 228/289 | 212/397 | 310/447 |
| Noms cachés, aujourd'hui | 246/289 | 307/393 | 375/455 |

**Têtes.** Quand les deux têtes sont appariées, la fusion directe fait la moyenne de leurs champs sans aligner leurs traits. Mesurée sur la tête seule (`scripts/head_plates.py`), elle a deux défauts :
- **Une surface de seuil.** À 50/50, 15 % de la surface de la tête ne vient d'aucun des deux parents, et jusqu'à 43 % pour certains couples.
- **Une petite tête avalée.** Une tête plus petite que l'autre disparaît dans la grosse.

Deux corrections ont été mesurées sur 14 couples dont la zone de tête a été vérifiée à l'œil :
- **Les ancres de surface appariées** (positions et latents interpolés) ne battent pas nettement la fusion directe. Leur réponse au poids est plus régulière, mais leur surface est moins propre.
- **La tête régénérée seule par le modèle de corps** (SDEdit masqué, corps intact) donne une tête d'un seul morceau dans 36 cas sur 70, contre 5 pour la fusion directe, mais parce qu'elle est floue : même la tête d'un parent seul perd museau et oreilles.

La fusion directe reste donc la méthode par défaut. Le prochain levier n'est pas la fusion mais un modèle qui dessine des visages nets.

Les comptes rendus détaillés sont dans **[reports/](reports/)**, avec un état de l'art pour chaque sujet : chimères, champs par os, fusion directe, appariement des squelettes, fusion des têtes. Feuille de route : [conception](docs/conception.md).

**Limites actuelles**
- Les surfaces du modèle de corps restent voilées, et les visages illisibles : la passe visage dense a été mise en pause.
- Les parents d'une chimère sont reconnaissables, mais encore collés plutôt que fondus.

---

## Démarrage rapide

```bash
python -m venv .venv
# Linux/macOS : source .venv/bin/activate   —   Windows : .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # GPU NVIDIA ; omettre --index-url pour la version CPU
pip install -r requirements.txt
pytest tests/ -v                                   # dont un test d'overfit (~10 s sur CPU)
```

### Quadrupèdes (étape 1)
```bash
python scripts/prepare_data.py --config configs/default_config.yaml
python scripts/train.py --config configs/default_config.yaml
python scripts/evaluate_families.py                # reconnaissance de famille
python scripts/evaluate_generation.py              # MMD, COV, 1-NNA, écart à la surface (~4 min)
python scripts/sample_and_export.py                # export pour la visionneuse
python -m http.server 8000 --directory viewer      # puis http://localhost:8000
```

Dans la visionneuse, le curseur $t \in [0, 1]$ montre la créature émerger du bruit.

Le chapitre II de la visionneuse montre les chimères de l'étape 2 : six couples de créatures d'Articulation-XL2.0, avec un curseur de poids d'un parent à l'autre et le choix entre la fusion directe des champs et sa régénération SDEdit (t0 = 0,3). Les points et les os sont colorés selon le parent dont ils viennent. Export (GPU, environ 10 min par couple, mis en cache dans `build/viewer_chimeras/`) :

```bash
python scripts/export_viewer_chimeras.py           # écrit viewer/data/chimeras.json
```

### Toutes espèces (étape 2)
```bash
python scripts/build_axl_cache.py --split train --workers 8          # cache Articulation-XL (~4,8 Go)
python scripts/build_axl_cache.py --split test
python scripts/build_appendage_annex.py --split train                 # os d'appendices (puis --split test)
python scripts/train_axl.py --config configs/appendage_config.yaml   # modèle de corps (entraîné sur Kaggle : scripts/kaggle_job.py)
python scripts/evaluate_axl.py --checkpoint <checkpoint.pt>
```

### Champs par os et chimères
```bash
python scripts/build_fields.py --shell --out data/cache/axl_fields_shell --train-animals 2000   # cache des champs (essai 14)
python scripts/train_fields.py --config configs/fields_trial14.yaml  # auto-encodeur de champs par os
python scripts/eval_fields.py --config configs/fields_trial14.yaml --checkpoint <checkpoint.pt> --set eval --refine 50
python scripts/field_blend_plates.py --out build/plates/blend --regenerate 0.3   # planche des chimères (fusion directe + SDEdit)
python scripts/chimera_n_plates.py                                   # chimères à N parents sur le modèle de corps
python scripts/eval_matching.py --pairs 300 --group animal           # appariement des squelettes, avec et sans les noms
python scripts/head_plates.py --out build/local_heads/heads          # mesure et planche des têtes seules
python scripts/head_plates.py --out build/local_heads/regen --regenerate-head 0.2,0.5   # tête régénérée seule (option)
```

## Organisation du code

```text
configs/     hyperparamètres (default_config.yaml : quadrupèdes, appendage_config.yaml : corps toutes espèces, fields_trial*.yaml : champs par os)
data/        générateur procédural SMAL-like, couplage OT, données Articulation-XL (data/axl)
models/      Point-DiT, encodeurs de squelette, flow matching, OT sur GPU, modèle à squelette libre, champs par os, générateur de codes
data/axl/    Articulation-XL, régions du corps, fusion des squelettes (chimera.py, chimera_n.py), modèles de régions appris
pipeline/    entraînement, EMA, fusion directe des champs, mesures des têtes, métriques
scripts/     préparation des données, entraînement (local et Kaggle), évaluation, planches de chimères, export
viewer/      visionneuse Three.js
docs/        résultats détaillés de l'étape 1, conception, rapport Articulation-XL, spécifications et plans
reports/     états de l'art et bilans de l'étape 2
```
