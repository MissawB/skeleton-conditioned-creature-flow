# Nettoyeur de surface appris : conception

Date : 2026-10-27. Ce document fait suite à l'étape 2b (passe visage, mise en pause).

## 1. Intention

Les créatures générées doivent laisser **reconnaître facilement leurs grandes parties** : pattes, queue, tête, oreilles, cornes, ailes. C'est le critère de l'utilisateur : « on doit pouvoir discerner les éléments qui la composent assez facilement ». Les détails fins (doigts, yeux, visages) viendront plus tard.

Aujourd'hui, ces parties sont des masses floues. L'exploration du 2026-10-27, menée sur `axl_v4` (60 créatures de test, 8192 points, z encodé depuis la vraie créature), l'a mesuré. Les distances sont en unités de créature : la créature tient dans la sphère unité, donc environ 2 unités de haut.

| | écart médian à la vraie surface | points à plus de 0.05 | couverture (médiane / p90) |
|---|---|---|---|
| générateur parfait (deux tirages de la vraie surface) | 0.013 | 0 % | 0.013 / 0.023 |
| `axl_v4` | 0.035 | **35 %** | 0.022 / 0.051 |
| `axl_v4`, créatures d'entraînement | 0.031 | 28 % | — |

Ces mesures disent quatre choses :
- **Les données sont fines.** Le modèle, lui, remplit une couche épaisse autour de la surface. Les animaux sont plus touchés (78 % des points à plus de 0.02) que les humanoïdes (65 %).
- **Ce n'est pas un effet de densité.** Générer à 2048 points, la taille d'entraînement, ne réduit pas le flou.
- **Ce n'est pas l'intégration.** Passer à 50 pas d'Euler ne change rien (mesuré sur le modèle de tête).
- **Ce n'est pas une affaire de points isolés.** Les points de la couche sont aussi denses que les autres. Retirer les 20 % les plus isolés ou resserrer chaque point vers ses voisins ne gagne que 2 à 8 points de pourcentage, et coûte en couverture : des parties fines s'effacent.

## 2. Ce qui a été décidé

**Un nettoyeur appris, appliqué après la génération** (choix de l'utilisateur, piste A).
- C'est un réseau séparé du générateur. Il apprend à ramener sur la surface des points qui s'en sont écartés.
- Il est entraîné **uniquement sur de vraies surfaces** du cache Articulation-XL, avec des écarts artificiels.
- On l'applique à la sortie de `axl_v4`, en une ou plusieurs passes.
- `axl_v4` n'est ni modifié ni réentraîné : le code z et les mélanges de chimères restent intacts.

**L'entraînement se fait sur Kaggle** (choix de l'utilisateur). Le cache doit y être envoyé comme jeu de données **privé**, ce qui demande l'accord de l'utilisateur avant l'envoi. Les essais de fumée tournent en local.

**Plan B.** Si le nettoyeur ne suffit pas, l'étape suivante est un nouveau modèle du corps (piste B : voisinage local dans le réseau, entraînement qui insiste sur la fin de la trajectoire), avec le nettoyeur en finition. L'utilisateur a accepté que `axl_v4` soit alors remplacé.

**Budget et passage au plan B** (choix de l'utilisateur) :
- **Arrêt tôt** : si l'essai court local (1 h au plus) ne fait pas descendre la part de points à plus de 0.05 **sous 25 %** sur de vraies générations de `axl_v4`, on passe au plan B sans long entraînement.
- **Arrêt au bout du budget** : au plus **une semaine de quota Kaggle (environ 30 h)**. Si les deux critères ne sont pas atteints alors (moins de 10 % à plus de 0.05 avec la couverture tenue, et une planche où chaque partie est nette), on passe au plan B.
- **Si un seul des deux critères passe** (les chiffres ou la planche), on s'arrête et l'utilisateur tranche.

## 3. Buts, non-buts, anti-buts

**Buts**, mesurés sur les mêmes 60 créatures de test que l'exploration, à 8192 points, avec z :
- **Points à plus de 0.05 de la surface : moins de 10 %** (35 % aujourd'hui).
- **Couverture qui ne recule pas** : médiane ≤ 0.022 et p90 ≤ 0.051, les valeurs de `axl_v4` brut. C'est le garde-fou contre les parties effacées.
- **Une planche** (créatures de test fixes ; vues réel / brut / nettoyé) **où chaque grande partie a un contour net.** Ce jugement de l'utilisateur fait partie du critère, à égalité avec les chiffres.
- Le même nettoyeur s'applique aux têtes générées par `head_trial3`. C'est une mesure secondaire : l'écart dans la tête est aujourd'hui de 0.0235.

**Non-buts** : les détails fins et les visages, la vitesse dans le navigateur, et les erreurs de forme du générateur. Une antenne que `axl_v4` n'a pas générée ne sera pas inventée par le nettoyeur.

**Anti-buts**, des échecs même si les chiffres s'améliorent :
- une surface nette mais des parties perdues : pattes fines, antennes, oreilles ;
- un nettoyeur qui « invente » une forme moyenne au lieu de suivre le nuage qu'on lui donne ;
- toute modification du code z ou du générateur.

## 4. Contraintes

- `.venv` uniquement, jamais le Python système ; pas de contournement SSL.
- Pur PyTorch, sans extension compilée. Le nettoyeur doit rester exportable en ONNX comme le générateur, car il s'exécutera à terme dans le navigateur.
- Ressources gratuites : Kaggle, soit environ 30 h de GPU par semaine en sessions de 12 h au plus. Reprise sur checkpoint obligatoire.
- Un seul job GPU à la fois en local.
- Confirmer avant tout envoi vers un service extérieur (jeu de données Kaggle), tout merge, toute suppression de checkpoint. L'utilisateur pousse lui-même.
- L'existant reste fonctionnel : entraînement et évaluation du corps et de la tête, export ONNX.

## 4 bis. Protocole de mesure et précisions (choix du concepteur après relecture)

**Protocole de l'exploration.** Le script jetable `haze_recon.py` doit être recommité, en premier, sous `scripts/measure_haze.py`. Les mesures se font ainsi :
- **Tirage** : 60 créatures du test, tirage pondéré 70/30 sans remise (`sampling_weights`, `np.random.default_rng(0)`), sur `AXLDataset(..., "test", num_points=8192, augment=False)`.
- **z** : `fm.encode(real[::4])`.
- **Génération** : 8192 points, 10 pas d'Euler, générateur `manual_seed(n)` pour la n-ième créature.
- **« Écart »** : distance de chaque point généré à son plus proche voisin dans le nuage réel de 8192 points, en médiane, au-delà de 0.05 et au-delà de 0.02.
- **« Couverture »** : la même distance prise dans l'autre sens (réel vers généré), en médiane et en p90.
- **« Générateur parfait »** : les points pairs du nuage réel comparés aux points impairs (2 × 4096).

**Référence remesurée.** Si le script recommité ne retrouve pas exactement 35 % / 0.022 / 0.051 (sources de non-déterminisme du GPU), la référence `axl_v4` remesurée par ce même script remplace ces nombres. Les seuils deviennent alors : moins de 10 % au-delà de 0.05, et une couverture qui ne dépasse pas la référence remesurée.

**Entrées à traiter.** Il n'existe pas de « z tiré au hasard » : z est déterministe, sans loi a priori. Les créatures viennent de codes réels ou de mélanges de codes réels. Le nettoyeur doit donc fonctionner :
- à **8192 points** (critère principal) et à **2048 points** (taille du navigateur), d'où des voisinages qui ne dépendent pas de la densité, par exemple par rayon ou normalisés ;
- sur des codes **mélangés** : contrôle secondaire sur 20 paires de créatures de test, avec z = moitié de l'un, moitié de l'autre. On vérifie à l'œil qu'il n'aggrave rien ; il n'y a pas de vérité terrain.

**Où tourne quoi.** En local, sur la RTX 4060 :
- les essais de fumée ;
- l'essai court de contrôle sur de vraies générations, d'une heure au plus ;
- les évaluations.

Les entraînements longs se font sur Kaggle. Les nuages de `axl_v4` servant à la validation sont générés en local ; seul le nettoyeur entraîné revient de Kaggle.

**Ce qui part sur Kaggle.** On envoie un export réduit : les positions des points seulement, sans les poids de peau, avec les squelettes si l'augmentation en a besoin. Articulation-XL est publique, mais l'envoi reste soumis à l'accord de l'utilisateur, avec la taille exacte annoncée avant.

## 5. Laissé au constructeur

- **Architecture du nettoyeur.** Par exemple, un réseau qui lit des voisinages locaux (patchs kNN) et prédit un déplacement vers la surface ou un « score » de débruitage, à la manière de la littérature sur le débruitage de nuages de points. La taille est libre, tant que le temps par créature reste raisonnable (à mesurer et à consigner).
- **Le modèle d'écart artificiel à l'entraînement.** C'est le point le plus délicat. La couche produite par `axl_v4` n'est pas un bruit gaussien isotrope : elle remplit un volume autour de la surface. Les distances mesurées (médiane 0.035, p90 0.09) donnent l'ordre de grandeur à couvrir. Le constructeur choisit la loi (gaussienne à niveaux variés, bruit orienté selon la normale, etc.) et vérifie qu'elle ressemble à celle du générateur, par exemple en comparant les histogrammes des distances à la surface.
- **Nombre de passes et pas de chaque passe**, à l'application.
- **Conditionnement éventuel** par le squelette : non requis.
- **Préservation de la densité.** Si le nettoyage tasse les points, faut-il rééchantillonner ?
- **Données d'entraînement** : cache principal augmenté (8192 points par créature) et, si utile, têtes denses.
- **Organisation du travail sur Kaggle** : notebook ou script, envoi du code, récupération des checkpoints.

Chaque choix est consigné, avec la mesure qui le justifie, dans le ledger d'exécution, puis dans `docs/resultats.md`.

## 6. Risques

- **Écart artificiel différent de la couche réelle.** Le nettoyeur serait bon sur ses données et faible sur `axl_v4`. Parade : mesurer tôt sur de vraies générations, avec un essai court avant tout long entraînement.
- **Lissage excessif** des parties fines. La couverture p90 est le garde-fou.
- **Ambiguïté** : quand la couche est plus épaisse que l'écart entre deux parties (deux pattes proches), un point peut être ramené sur la mauvaise partie.
- **Limites de Kaggle** : quotas, durée des sessions, envoi de 4,7 Go.
