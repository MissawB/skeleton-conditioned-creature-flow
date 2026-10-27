# Nouveau modèle du corps qui garde les parties : conception

Date : 2026-10-27. Ce document fait suite au nettoyeur de surface (arrêt tôt, voir `docs/resultats.md`, section « Nettoyeur de surface : essai court ») et remplace le « plan B » de `2026-10-27-nettoyeur-surface-design.md`.

## 1. Intention

Le but final du projet est une machine à **chimères originales** : on mélange 2 ou 3 parents avec des dosages, et on obtient une créature nouvelle. Recopier fidèlement une créature existante n'a pas de valeur en soi. Mais **un trait ne passe dans une chimère que si la représentation de la forme le contient**. Aujourd'hui, `axl_v4` efface justement les traits qui font l'identité d'une créature.

Ce que l'utilisateur voit et rejette, par ordre d'importance :
1. l'insecte perd ses ailes et ses antennes ;
2. la tête cubique du robot devient ronde ;
3. le flou autour des surfaces, qui vient après.

**L'état des lieux du 2026-10-27** (60 créatures d'évaluation, nuages de `data/cache/haze/eval_8192.npz`) dit pourquoi. Un point réel est dit « perdu » si `axl_v4` ne met aucun point à moins de 0.03 de lui.

| distance du point réel au squelette (segments des os) | part des points | perdus |
|---|---|---|
| < 0.05 | 14 % | 11 % |
| 0.05 – 0.10 | 24 % | 19 % |
| 0.10 – 0.15 | 18 % | 25 % |
| 0.15 – 0.25 | 22 % | 38 % |
| 0.25 – 0.40 | 15 % | 53 % |
| > 0.40 | 8 % | 51 % (animaux 64 %) |
| **tous** | | **31 %** |

- **Le squelette est bien habillé.** Même les os de 1 à 20 points sont couverts à 100 % en médiane.
- **Ce qui dépasse des os est perdu** : ailes, antennes, coins d'une tête cubique, carapaces, grandes oreilles. Beaucoup de rigs n'ont aucun os pour ces parties. L'insecte, par exemple, est monté sur un squelette humanoïde Mixamo, et ses ailes sont rattachées au bassin.
- Ces parties ne sont décrites que par le **code de forme z, 64 nombres calculés sur 2048 points**. Il garde l'allure générale et efface le reste. La passe visage avait déjà montré la même chose : le code du corps ne décrivait pas les visages.
- Le nettoyeur appris l'a confirmé : le flou de `axl_v4` n'est pas du bruit, mais une couche cohérente doublée d'erreurs de forme.

## 2. Ce qui a été décidé (par l'utilisateur)

- **Périmètre : le modèle d'abord.** Cette étape livre un nouveau modèle du corps qui garde les parties de chaque créature, avec une représentation de forme **conçue pour être mélangée**. Les chimères elles-mêmes (interface, choix des parents, dosages dans le navigateur) relèvent de l'étape suivante.
- **`axl_v4` peut être remplacé.**
- **Règle des chimères, qui guide la représentation** :
  - le résultat doit être **logique** ;
  - une partie peut apparaître réduite (une demi-aile qui ressemble à une petite aile), mais jamais en morceaux : pas de bouts flottants, pas d'antenne coupée net, pas de débris, pas de deux formes superposées ;
  - aux extrêmes, à 90 % d'insecte, les antennes sont complètes ; à 10 %, il n'en reste aucune trace ;
  - la forme d'ensemble (proportions, allure) se fond en continu entre les parents ;
  - les traits fusionnent, sans patchwork.
- **Ce qui compte, dans l'ordre** : les parties sans os présentes, puis les formes typées respectées, puis le flou.

## 3. Buts, non-buts, anti-buts

**Buts**, sur les 60 créatures d'évaluation du protocole `scripts/measure_haze.py` (z, ou ce qui le remplace, calculé sur la vraie créature) :
- **Points perdus loin du squelette (> 0.25) : de 52 % à moins de 30 %.** C'est la mesure principale. Elle est calculée comme dans l'état des lieux, par regroupement des deux dernières lignes du tableau.
- **Points perdus, tous confondus : de 31 % à moins de 18 %.**
- **Le flou ne recule pas** : la part de points générés à plus de 0.05 reste ≤ 34.7 % (ce serait un bonus de la faire baisser).
- **Une planche de parents**, les 6 créatures fixes de la planche de l'essai plus des cas choisis : l'insecte et ses ailes et antennes, le robot à tête cubique, au moins un animal à cornes ou à grandes oreilles. **Les parties sans os doivent y être reconnaissables.** Ce jugement de l'utilisateur fait partie du critère, à égalité avec les chiffres.
- **Une planche de mélange** (contrôle de « mélangeabilité ») : sur 6 paires de créatures très différentes, aux dosages 10 / 50 / 90 %, avec la règle de mélange la plus simple que permet la représentation. On vérifie à l'œil que c'est **logique** au sens du §2. Ce n'est pas une interface de chimères, seulement la preuve que la représentation s'y prête. L'utilisateur juge.

**Non-buts** : l'interface et le choix des parents ; la vitesse dans le navigateur (à mesurer et consigner, sans contrainte à cette étape) ; les visages et détails fins ; une loi a priori pour tirer des créatures sans parent.

**Anti-buts**, des échecs même si les chiffres s'améliorent :
- une représentation qui garde les parties mais dont le mélange produit des débris, des bouts flottants ou deux créatures superposées ;
- un modèle qui recopie des fragments d'entraînement au lieu de généraliser (mesuré sur le test, jamais sur l'entraînement) ;
- un squelette qui ne sert plus à rien : la sensibilité au squelette ne doit pas tomber sous celle de `axl_v4` (0.19).

## 4. Contraintes

- `.venv` uniquement, jamais le Python système ; pas de contournement SSL ; pur PyTorch, sans extension compilée ; exportable en ONNX comme `axl_v4`.
- Ressources gratuites : RTX 4060 portable (8 Go) en local, Kaggle pour les entraînements longs, comme décidé pour le nettoyeur. Un seul job GPU local à la fois.
- Confirmer avant tout envoi vers un service extérieur (taille annoncée), tout merge, toute suppression de checkpoint ; l'utilisateur pousse lui-même.
- L'existant reste fonctionnel : `axl_v4`, la passe visage, le nettoyeur, les exports.
- Données : le cache Articulation-XL existant (40 218 créatures d'entraînement, 1 736 de test, 8192 points avec poids de peau), le tirage 70/30 animaux/humanoïdes et l'augmentation par le squelette.

## 5. Choix du concepteur (à vérifier par l'utilisateur)

- **Budget et arrêt tôt**, sur le modèle du nettoyeur :
  - un essai court en local (≤ 2 h) compare le nouveau modèle à une base `axl_v4` entraînée avec le même budget ;
  - si les points perdus loin du squelette ne baissent pas d'au moins 10 points par rapport à cette base, on s'arrête et on fait un rapport ;
  - sinon, l'entraînement long se fait sur Kaggle, **au plus 30 h**.
- **Mesure** : `scripts/measure_haze.py` est étendu avec la mesure des points perdus par distance au squelette. Les jeux de nuages et la sélection des créatures restent ceux du nettoyeur (évaluation et validation disjointes ; checkpoint choisi sur la validation).
- **Représentation de forme** : piste privilégiée, une **description en plusieurs jetons** à la place du vecteur unique de 64 nombres. Un encodeur à requêtes apprises lit le nuage entier en 8192 points, et le réseau de génération consulte ces jetons à chaque couche. Si les jetons s'alignent mal d'une créature à l'autre, le mélange devient difficile ; le constructeur le vérifie par la planche de mélange, et peut choisir une autre représentation si elle répond mieux au §2.

- **Squelette de la planche de mélange** : c'est **celui du parent dominant** (90 % et 50 % : parent A ; 10 % : parent B). Seule la représentation de forme est mélangée. Mélanger les squelettes, surtout de structures différentes (rig humanoïde contre quadrupède), relève de l'étape des chimères. La planche teste donc la mélangeabilité du code de forme, pas une chimère complète. Garde-fou de sensibilité au squelette : il est mesuré comme pour `axl_v4` (`pipeline/creature_eval.skeleton_sensitivity`), code fixé et squelette changé.
- **Planche et arrêt avant Kaggle** :
  - l'envoi vers Kaggle demande de toute façon l'accord de l'utilisateur ;
  - à ce moment, on lui montre les chiffres de l'essai court **et** les deux planches (parents, mélange) ;
  - s'il juge que le mélange donne des débris ou des superpositions, on s'arrête et on fait un rapport, même si les chiffres passent.
- **Mesures sur la sortie brute du générateur.** Les buts du §3 se mesurent sans le nettoyeur, qui a échoué sur ce type de flou et peut effacer des parties fines. Le résultat avec le nettoyeur en finition est consigné à titre indicatif.
- **« Livré » veut dire** : checkpoint, export ONNX testé (parité), mesures et planches dans `docs/resultats.md`, plus le temps de génération dans le navigateur, mesuré comme pour `axl_v4`. Hors de cette étape :
  - remplacer `axl_v4` dans le visualiseur et le Space HF ;
  - rendre la passe visage compatible avec le nouveau corps.

## 6. Laissé au constructeur

- L'architecture précise : nombre et taille des jetons, encodeur, manière dont le générateur les lit, taille du générateur.
- La règle de mélange utilisée pour la planche de contrôle, la plus simple qui respecte le §2.
- Ce qui aide les parties fines à l'entraînement : pondération des points loin du squelette, densité de points, insistance sur la fin de la trajectoire.
- Le traitement du flou, s'il vient en même temps (voisinage local, etc.) ; le nettoyeur existant peut servir de finition.
- L'organisation sur Kaggle (outils prévus dans le plan du nettoyeur, tâches 5 et 6, non réalisées).

Chaque choix est consigné, avec la mesure qui le justifie, dans le ledger d'exécution puis dans `docs/resultats.md`.

## 7. Risques

- **Jetons non alignés** : deux créatures n'ont pas leurs parties dans les mêmes jetons, et le mélange donne des superpositions. Parade : la planche de mélange tôt, dès l'essai court.
- **Surapprentissage** d'un code trop riche : le modèle recopie au lieu de comprendre. Parade : mesures sur le test seulement, et comparaison entraînement / test.
- **Squelette ignoré** encore plus qu'avec `axl_v4`, si le code décrit tout. Parade : la sensibilité au squelette, en garde-fou.
- **Coût** : un encodeur sur 8192 points et un générateur plus gros pourraient dépasser les 8 Go en local ou le budget Kaggle.
