# Régénérer la tête seule d'une chimère (SDEdit masqué) : conception

Date : 2026-12-09. Ce document fait suite à `reports/État de l'art fusion des têtes.md`, qui appelle cette piste « option B » aux §7 à §9 et « option C » dans le tableau du §3. C'est la même : un SDEdit masqué sur la tête.

## 1. Intention

Avec la fusion directe des champs, la tête d'une chimère est faite de pans collés (surface de seuil) ou d'une petite tête avalée par la grande. Les ancres appariées ne font pas nettement mieux (§9). L'idée est de garder le corps de la fusion directe tel quel, et de laisser le modèle génératif redessiner la tête seule sur le squelette fusionné.

**Ce que l'utilisateur a décidé :**
- **La priorité est une tête d'un seul morceau,** même un peu floue. La netteté des traits passe après.
- **L'approche retenue est le SDEdit masqué avec `appendage_v1`,** et non le modèle de tête dense `head_trial3`.

## 2. Buts, non-buts, anti-buts

- **But :** bien plus de têtes d'un seul morceau que la fusion directe (8/70 au §9), avec une tête qui suit encore les poids.
- **Non-buts :** la netteté du visage (c'est l'affaire du modèle de surface et de la passe visage en pause), et l'appariement des squelettes.
- **Anti-buts :**
  - **Un corps modifié.** Les points hors de la tête doivent rester ceux de la fusion directe.
  - **Une couture visible au cou,** c'est-à-dire une tête qui flotte ou un trou entre la tête et le cou.
  - **Une tête qui ne dépend plus des parents.** Si la part perçue ne suit plus le poids (corrélation bien en dessous de 0,9), la tête est soudée, mais c'est une autre tête.

## 3. Approches envisagées

| Approche | Ce qu'elle fait | Pour | Contre |
|---|---|---|---|
| **SDEdit masqué, `appendage_v1` (retenue)** | Seuls les points de la tête sont bruités à t0. À chaque pas, les points du corps sont remis sur leur trajectoire connue, à la manière de RePaint, et ceux de la tête sont débruités librement. | Peu de code et pas d'entraînement. Le modèle soude déjà les morceaux (17/30 têtes d'un tenant avec le SDEdit global, §5). | La tête sera floue : le SDEdit global effaçait museau et oreilles. |
| Modèle de tête dense `head_trial3` | Régénère un recadrage de 8192 points autour de la tête, puis le recolle avec `face_pass.blend_head`. | Une tête plus dense, peut-être plus nette. | Le modèle est en pause (écart 0,0235 pour un seuil de 0,018), le mélange des codes de tête est à inventer et la couture du cou à gérer. |
| Codes d'os, `BoneCodeFlow` | Régénère les codes des os de tête. | Il reste dans la représentation des champs. | Écartée : le générateur échoue sur les créatures jamais vues (0,615 de points perdus loin). |

## 4. Conception

### 4.1 Échantillonnage masqué

`CreatureFlowMatching.sample` (`models/creature_flow.py`) prend déjà `start` et `t0`. On y ajoute un masque optionnel `regenerate` de forme (B, N), vrai pour les points à redessiner.

- Le bruit est apparié au nuage de départ par OT, comme aujourd'hui.
- Au pas i, avec t = i / num_steps, les points hors masque sont posés à `(1 − t)·bruit + t·départ`, sur leur propre chemin. Seuls les points du masque suivent la vitesse du modèle.
- À la fin, les points hors masque sont exactement ceux du départ.
- Sans masque, le comportement actuel est inchangé (tests existants).

### 4.2 Quels points sont la tête

On réutilise `pipeline/head_measure.head_zone` et la règle de `head_points` : un point est dans le masque si son os le plus proche est un os de la zone de tête. Le cou est donc exclu, comme dans la mesure.

**Mon choix, à vérifier à la lecture :** une bande de transition au cou. Les points du cou à moins d'une petite distance de la zone de tête sont régénérés eux aussi, pour que la tête se raccorde au cou au lieu d'être posée dessus. Sa largeur est un réglage, et la mesure se fait avec et sans bande.

### 4.3 Départ et densité

On part du nuage de la fusion directe sous-échantillonné à 8192 points, comme le SDEdit global de `head_plates.py`. Les codes des parents sont lus et mélangés comme dans `field_blend_plates.regenerated_child`.

### 4.4 Mesure

`scripts/head_plates.py` reçoit une méthode `sdedit-head <t0>` :
- sur les 14 couples relus (§9), aux 5 poids habituels ;
- avec un balayage t0 ∈ {0,1 ; 0,2 ; 0,3 ; 0,5}, puisque la bonne fenêtre pour une tête seule n'est pas connue ;
- à côté de la fusion directe et du SDEdit global à 0,3, qui servent de références.

Les chiffres sont ceux du §9 : corrélation poids / part, contrôle aux extrêmes, écart |part − poids|, grumeaux, **têtes d'un seul morceau**. On ajoute une vérification que le corps est inchangé : l'écart maximal hors masque doit être nul. La planche zoomée sur les têtes est rendue comme aujourd'hui.

**Critère de réussite proposé :**
- au moins la moitié des têtes d'un seul morceau (35/70) pour le meilleur t0 ;
- une corrélation poids / part d'au moins 0,90 ;
- et une planche que l'utilisateur juge mieux soudée que la fusion directe.

Si aucun t0 n'y arrive, on s'arrête et on en reparle.

## 5. Contraintes

- **Calcul :** le travail GPU se fait sur Kaggle (`scripts/kaggle_job.py`). En local, on ne fait que du CPU : tests et préparation des envois.
- **Envois :** tout envoi de données vers Kaggle est confirmé avec sa taille. On relève les heures consommées avant chaque lancement (quota de 30 h par semaine).
- **Environnement :** Python du `.venv`, et tests avec `CUDA_VISIBLE_DEVICES=-1`.
- **Modèle :** `appendage_v1` est le checkpoint `checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt`, celui que `head_plates.py` utilise par défaut.

## 6. Laissé au constructeur

- La largeur par défaut de la bande au cou.
- Le nombre de pas d'Euler (10 aujourd'hui), s'il faut plus de pas pour la tête seule.
- La forme exacte des tests : par exemple, un masque vide rend le départ et un masque plein revient au SDEdit global.
- Les résultats sont consignés en §10 du rapport sur les têtes.
