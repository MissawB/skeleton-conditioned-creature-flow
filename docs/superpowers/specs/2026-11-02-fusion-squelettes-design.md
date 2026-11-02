# Fusion des squelettes : premier prototype de chimère

Date : 2026-11-02. Ce document fait suite à l'état de l'art `reports/État de l'art chimères.md` (priorités 2 et 3) et à la mesure de la présence (`docs/resultats.md`, dernière section). La conception générale est dans `docs/conception.md` (étape 3).

## 1. Intention

**Ce que doit montrer le prototype.** À partir de deux créatures très différentes et d'un pourcentage, le modèle actuel (`appendage_v1`) doit produire une chimère qui tient, sans aucun réentraînement.

**Ce qui manque pour cela, c'est le squelette de l'enfant.** Tout le reste est prêt :
- la présence par articulation, qui fonctionne si le code est lu sur un nuage cohérent (mesure du 02/11) ;
- le code de forme z ;
- les rigs étendus avec leurs os d'appendice.

Le seul code de chimère du dépôt, `pipeline/hybrid_splicer.py`, est une greffe à topologie fixe (35 articulations nommées des anciens quadrupèdes). Il ne sert pas ici.

**Pourquoi le squelette d'abord.** Le squelette fixe la silhouette : mélanger les codes sur le squelette d'un seul parent fait basculer la créature d'un parent à l'autre vers 50 % (planches `scripts/parts_plates.py`). La qualité des chimères dépendra donc d'abord de la fusion des squelettes.

## 2. Ce que l'utilisateur a décidé

- **Le premier test.** Deux parents bien différents. Par défaut, un quadrupède (chien ou loup) et un oiseau, puis d'autres couples contrastés.
- **Deux échecs, l'un aussi grave que l'autre** :
  - le **patchwork** : des ailes simplement collées sur un chien, avec une jointure visible ;
  - la **bouillie** : on ne reconnaît plus aucun des deux parents.
- **Le rôle du pourcentage.** À 80 % chien et 20 % oiseau, on veut un chien qui a très légèrement l'allure d'un oiseau, avec de petites ailes. Le pourcentage règle donc deux choses à la fois :
  - pour les **parties communes** (pattes, tête, colonne, queue), une position et des proportions intermédiaires, pondérées ;
  - pour les **parties propres à un parent** (les ailes de l'oiseau), une présence égale au poids de ce parent. À 20 % on a de petites ailes, à 0 % plus rien, à 100 % des ailes entières.
- **Le résumé suivant a été validé tel quel** :
  - le prototype est un script qui produit des planches d'images ;
  - il n'est pas branché sur la visionneuse ;
  - la correspondance entre les os est automatique, sans intervention de l'utilisateur.

## 3. Ce que je propose (mes choix, à vérifier par l'utilisateur à la lecture)

### 3.1 Un module de fusion pur, sans modèle : `data/axl/chimera.py`

**Entrée.** Deux squelettes étendus, A et B (articulations, parents, et quelles articulations sont des os d'appendice), dans le repère du cache :
- le haut est +Y et l'avant +X ;
- la créature tient dans la sphère unité.

S'y ajoute un poids `w` (celui de A ; B a `1 − w`).

**Sortie.** Un squelette d'enfant (articulations, parents, présence) que `CreatureDiT` accepte tel quel. Il est accompagné, pour chaque parent, de la présence que reçoivent ses propres articulations dans l'enfant ; elle sert à lire son code (§3.2).

**Étapes :**

1. **Découper en chaînes.** Chaque squelette est découpé aux articulations qui branchent : une chaîne va d'une articulation à branchement (ou de la racine) jusqu'au branchement suivant ou à une extrémité. Les chaînes forment un arbre.

2. **Décrire chaque chaîne par sa géométrie**, puisque les noms d'articulations d'Articulation-XL ne sont pas fiables (à la manière de Muses). On retient :
   - le point d'attache et l'extrémité, relatifs à la racine ;
   - la direction et la longueur ;
   - le côté (signe de Z) ;
   - le nombre de descendants ;
   - le drapeau « os d'appendice ».

3. **Apparier les chaînes de façon hiérarchique** (à la manière de CharacterMixer) :
   - les deux racines s'apparient ;
   - puis, pour chaque paire de chaînes appariées, leurs chaînes filles s'apparient par l'algorithme hongrois, avec une option « non appariée » à coût fixe ;
   - le coût est une distance entre descripteurs ;
   - une chaîne non appariée emporte toute sa descendance ;
   - la gauche ne doit pas s'apparier avec la droite.

   **Contraintes structurelles (mon choix).** Le coût seul pourrait apparier les ailes de l'oiseau aux pattes avant du chien, et on obtiendrait un mélange patte-aile : c'est exactement la bouillie à éviter. Le coût est donc complété par des règles dures, automatiques et identiques pour tous les couples :
   - une chaîne qui touche le sol (son extrémité est près du point le plus bas de la créature) ne s'apparie qu'à une chaîne qui touche aussi le sol ;
   - une chaîne d'os d'appendice ne s'apparie qu'à une autre chaîne d'appendice ;
   - deux chaînes dont le nombre de descendants est très différent ne s'apparient pas.

   Comme ces règles ne dépendent pas du couple, elles ne relèvent pas du réglage à la main interdit par les anti-buts. Le constructeur peut ajuster leurs seuils, mais une seule fois et pour tous les couples. Sur le couple chien–oiseau, la planche doit montrer les ailes **non appariées**.

4. **Fusionner les chaînes appariées.** Le prototype ne connaît que les appariements 1-1 et 1-0 (**mon choix**). Une chaîne n'est jamais appariée à plusieurs chaînes de l'autre parent :
   - un serpent face à un quadrupède garde sa colonne appariée à celle du chien ;
   - les pattes en trop restent non appariées et s'effacent avec le poids de leur parent.

   Deux chaînes appariées ont souvent des nombres d'articulations différents. Leurs articulations sont placées ainsi :
   - on prend **l'union des paramètres de longueur d'arc normalisée** des articulations de A et de B ;
   - chaque chaîne est rééchantillonnée en ces paramètres, puis les positions sont interpolées avec `w`.

   Chaque coude et chaque genou de chaque parent reste ainsi une articulation de l'enfant. Le nombre d'articulations ne change pas avec `w` : la topologie de l'enfant reste fixe, ce qui évite les sauts.

5. **Garder les chaînes non appariées (cas 1-0)** :
   - la chaîne est accrochée à la position fusionnée de son point d'attache, avec sa forme d'origine relative à ce point ;
   - sa présence est le poids de son parent ;
   - ses articulations sont rapprochées de leur attache en proportion de cette présence, exactement comme dans l'augmentation d'entraînement (`deform` : `ancre + présence × (articulation − ancre)`).

   Les os d'appendice suivent la même règle : on ne les retire jamais en silence. Le modèle sans ses os d'appendice est bien pire (perdus loin 26 % → 62 %).

6. **Assurer les extrémités** (**mon choix**). La règle « topologie constante » prime sur une égalité stricte avec le parent. À `w = 1`, l'enfant a la géométrie de A :
   - les chaînes non appariées de B ont une présence nulle ;
   - chaque articulation d'origine de A est à sa place exacte ;
   - les articulations venues de B dans les chaînes appariées sont posées sur les os de A, là où leur paramètre d'arc les place.

   L'enfant a donc la forme de A, avec un squelette un peu plus dense. Le cas `w = 0` est symétrique pour B. Le test vérifie ces positions, pas une égalité articulation pour articulation.

   Une articulation au milieu d'une chaîne ne peut pas être cachée par une présence nulle : cela la masquerait comme du padding et couperait la chaîne. La densité est donc assumée. Le §7 dit comment la surveiller.

### 3.2 Le code de forme : lu sur le parent après effacement de ses parties

C'est la conséquence directe de la mesure de présence. Avec le code de la créature entière, une partie retirée repousse sans os : les points hors surface passent de 23 % à 44 %. Avec un code lu sur le nuage rétréci, l'effacement est propre.

**Procédure pour chaque parent :**
- on déforme son nuage (`AXLDataset.deformed(params=…)`) en donnant à ses articulations non appariées la présence qu'elles ont dans l'enfant ;
- on lit son code sur ce nuage (comme `encoder_cloud`).

**Code de l'enfant.** C'est le mélange pondéré des deux codes, renormalisé comme le prévoit la conception : `z = w z_A + (1 − w) z_B`, mis à la norme `w‖z_A‖ + (1 − w)‖z_B‖`.

**Témoin.** Une colonne de chaque planche montre la même chimère **sans code**, puisque la mesure de présence a montré que c'est un repli honnête.

Le bruit de départ est le même pour tous les poids d'un couple, comme le prévoit la conception.

### 3.3 Le script : `scripts/chimera_plates.py`

**Couples.** Les parents sont pris dans le jeu de test (les créatures que le modèle n'a jamais vues). Le jeu de données n'a pas d'étiquette d'espèce (seulement animal ou humanoïde), et les couples sont choisis ainsi :
- un couple **quadrupède–oiseau**, choisi à la main par le constructeur en regardant des rendus (les noms d'articulations comme « wing » aident à trouver les oiseaux) ;
- 4 ou 5 autres couples **très contrastés**, par exemple insecte–humanoïde ou serpent ou poisson–quadrupède. On peut s'aider de `distinct_pairs` (`scripts/parts_plates.py`), qui retient les paires de nuages les plus éloignées.

Les UUID retenus sont écrits dans le script pour que la planche soit rejouable.

**Planche de chimères (`docs/axl/chimera.png`).** Une ligne par couple, avec :
- le parent A ;
- puis les poids 100/0, 80/20, 50/50, 20/80 et 0/100 ;
- puis le parent B ;
- et la colonne témoin 50/50 sans code.

Sous chaque enfant, son squelette fusionné est dessiné en filigrane, avec les chaînes non appariées colorées selon leur parent.

**Mesures (`docs/axl/chimera.json`),** sur un curseur fin (pas de 0.1) pour chaque couple :
- **Continuité.** La distance de Chamfer entre enfants successifs. Un saut isolé signale une bascule. Comme pour la présence, on compare le plus grand saut au saut médian du couple.
- **Part perçue.** On calcule `p_A = d_B / (d_A + d_B)`, où d est la distance de Chamfer de l'enfant au nuage généré de chaque parent (aux extrémités du curseur). La courbe `p_A(w)` doit monter, et sa forme dit si 80/20 reste bien du côté de A : c'est l'anti-but « 90/10 donne 50/50 ».

Les temps de fusion et de génération sont rapportés, comme le veut la contrainte du projet.

### 3.4 Où va le compte rendu

Une nouvelle section de `docs/resultats.md`, avec les deux planches (avec et sans code) et le tableau des mesures. L'utilisateur juge le résultat sur la planche.

## 4. Buts, non-buts, anti-buts

**Buts :**
- Un squelette d'enfant pour n'importe quel couple du catalogue, en quelques millisecondes, sans paramètre à régler à la main par couple.
- Des extrémités exactes : à 100 %, l'enfant est le parent.
- Une topologie constante le long du curseur.
- Une planche que l'utilisateur peut juger sur les deux échecs (patchwork et bouillie) et sur la règle « 80/20 = un chien à peine oiseau, avec de petites ailes ».

**Non-buts (pour ce prototype) :**
- Trois parents. La structure doit le permettre plus tard, mais le prototype n'en fait que deux.
- La visionneuse et la génération dans le navigateur.
- Le mode aléatoire.
- Les variantes de mélange :
  - plusieurs codes sur le même squelette (somme des vitesses) ;
  - un calendrier de z ;
  - un chemin des codes passant par le catalogue ;
  - le mélange dans l'attention.

  Elles viendront après, si la planche les justifie.
- Tout entraînement, et toute modification de `CreatureDiT`.
- La branche des champs par os : la même fusion pourra leur servir plus tard, mais on ne les touche pas.

**Anti-buts :**
- Un enfant dont le squelette change de topologie au milieu du curseur, ce qui ferait sauter la forme.
- Des os d'appendice perdus en silence pendant la fusion.
- Des réglages faits à la main pour un couple précis qui feraient passer la planche sans rien prouver pour les autres.

## 5. Contraintes

- Le Python de `.venv` (le Python système n'a pas CUDA).
- Le modèle `checkpoints/kaggle_s2/checkpoints/model_epoch_058.pt` et la configuration `configs/appendage_config.yaml`.
- La fusion est en numpy pur et testée unitairement sur de petits squelettes jouets, comme `tests/test_measure_presence.py`. Elle doit pouvoir être portée plus tard en JS pour la visionneuse : pas de dépendance lourde, seulement un algorithme hongrois (`scipy.optimize.linear_sum_assignment`, déjà disponible).
- Le travail se fait sur une branche dédiée partant de l'état actuel, et rien n'est commité sans l'accord de l'utilisateur.

## 6. Laissé au constructeur

- Les poids exacts du coût d'appariement, et le coût de l'option « non appariée ».
- Le traitement de la racine quand les deux parents la placent différemment, par exemple au bassin pour l'un et au thorax pour l'autre.
- Le choix précis des couples, dans le respect du §3.3.
- La mise en page exacte de la planche.

## 7. Risques

- **Une présence intermédiaire trop grosse.** À mi-présence, une partie garde 1,3 à 1,4 fois trop de points (mesure du 02/11). De « petites ailes » à 20 % pourraient sortir moyennes. Si c'est le cas, une courbe sur la présence (par exemple `w²`) se règle dans le script, sans toucher au modèle.
- **Des squelettes plus denses que ceux de l'entraînement.** L'union des paramètres d'arc ajoute à chaque parent les articulations de l'autre. Une colonne de 3 os face à une de 30 en reçoit 33, très rapprochées, ce que le modèle n'a peut-être jamais vu. Pour le savoir sans ambiguïté, la planche ajoute une colonne qui génère chaque parent sur son squelette « densifié » (l'enfant à `w = 1` et à `w = 0`) à côté de sa génération sur son vrai squelette. Si les deux diffèrent nettement, il faudra fusionner les articulations trop proches (en dessous d'un seuil de distance).
- **Des orientations ratées.** 6 % des créatures du cache sont mal orientées et le sens de l'avant n'est pas vérifié. Un couple dont un parent est retourné donnera une chimère absurde pour une raison qui n'a rien à voir avec la fusion. On écarte ces couples à la sélection.
- **Le patchwork reste possible même avec un bon squelette.** Le code mélangé peut ne correspondre à aucune créature cohérente. La colonne sans code sert justement à séparer ce que fait le squelette de ce que fait le code.
