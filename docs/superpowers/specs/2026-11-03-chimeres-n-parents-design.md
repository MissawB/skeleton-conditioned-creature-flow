# Chimères à plusieurs parents, avec traits tirés au hasard : conception

Date : 2026-11-03. Ce document prolonge `2026-11-02-fusion-squelettes-design.md`, dont les buts, contraintes et anti-buts restent valables, et le prototype à deux parents (`data/axl/chimera.py`, `scripts/chimera_plates.py`, résultats dans la dernière section de `docs/resultats.md`). L'utilisateur a jugé la planche à deux parents « bien ».

## 1. Intention

L'utilisateur veut pouvoir mélanger **plus de deux parents** (trois, quatre…), avec deux choses à la fois :
- **une forme générale mélangée** : la silhouette et les proportions d'ensemble viennent de tous les parents, selon leurs pourcentages ;
- **des caractéristiques tirées au hasard** : d'un tirage à l'autre, les mêmes parents aux mêmes pourcentages donnent des créatures différentes, chaque partie étant tirée vers tel ou tel parent.

Cela rejoint la finalité du projet (`docs/conception.md`) : des chimères pondérées de deux ou trois parents, ou tirées au hasard.

## 2. Ce que l'utilisateur a décidé

- **Le hasard agit partie par partie, y compris sur les parties communes.** Une tête peut sortir surtout crocodile pendant que les pattes sortent surtout éléphant. Les parties que tous les parents ont ne sont donc pas simplement mélangées aux pourcentages globaux.
- **Une partie propre à certains parents garde une taille proportionnelle** à son poids, comme les petites ailes à 20 % du prototype à deux parents. Elle n'est jamais tirée « en entier ou rien ».
- **Les deux modes à la fois** :
  - l'utilisateur choisit les parents et leurs pourcentages ;
  - ou le hasard tire les parents et les pourcentages dans le catalogue.
- La planche à deux parents convient. Ce travail l'étend sans la remettre en cause.

## 3. Ce que je propose (mes choix, à vérifier par l'utilisateur à la lecture)

### 3.1 Une fusion à N parents

`fuse` s'étend à une liste de parents `[P_1 … P_N]` et à des poids globaux `w` (de somme 1).

**Squelette commun construit parent par parent, dans l'ordre de la liste.** On part de P_1, puis on apparie P_2, P_3… au squelette commun déjà construit, avec les règles actuelles :
- algorithme hongrois avec option « non appariée » ;
- règles dures sol/appendice/côté ;
- descente à travers le tronc, d'un seul côté à la fois ;
- cohérence des ancêtres.

Une chaîne du squelette commun a ainsi un ensemble de **membres**, les parents qui la possèdent. Une chaîne qui ne s'apparie à rien devient une nouvelle chaîne du squelette commun, accrochée au point correspondant à son attache, avec son seul parent comme membre.

Une partie partagée par deux parents seulement, par exemple les ailes d'un oiseau et celles d'une abeille, se fond donc aussi.

**Mon choix sur l'ordre** : c'est l'ordre de la liste, jamais l'ordre des poids. Ainsi la topologie de l'enfant ne dépend pas des pourcentages, comme à deux parents. Un curseur qui bouge ne fait donc pas sauter la forme.

Pour calculer les coûts d'appariement, une chaîne du squelette commun prend la géométrie de son premier membre.

**Géométrie de l'enfant**, généralisation directe des règles à deux parents :
- **Chaîne dont les membres forment l'ensemble S.**
  - Présence : `p = Σ_{i∈S} w'_i`, où `w'` est le poids de la partie pour ce tirage (§3.2).
  - Positions : moyenne des géométries des membres, pondérée par `w'_i / p`, sur l'union de leurs paramètres d'arc.
  - Rétrécissement : la chaîne est rapprochée de son attache en proportion de `p`, comme dans l'entraînement.
  - Une chaîne présente chez tous les parents a `p = 1`.
- **Chaîne virtuelle.** Un parent qui n'est pas membre d'une chaîne mais atteint, à travers elle, un de ses membres plus bas la « traverse » : sa géométrie s'y réduit au point de son attache, comme les os virtuels actuels. Il compte dans la présence de cette chaîne.
- **Équivalence obligatoire.** Avec deux parents et une dose de hasard nulle, l'enfant est celui de la fusion actuelle, à `1e-6` près (même topologie, mêmes positions, mêmes présences). Les tests du prototype restent valables.

### 3.2 Le hasard, partie par partie

**Ce qu'est une partie** (mon choix) :
- **Le corps** est le seul chemin de la colonne : les chaînes qui vont de la racine jusqu'à la tête. La tête est l'extrémité la plus en avant et en haut (`x + y` maximal) parmi les chaînes qui ne touchent pas le sol et ne sont pas des appendices. Le corps ne comprend que ce chemin.
- **La tête** est une partie à elle seule. Elle regroupe tout ce qui pend de la dernière chaîne du chemin : mâchoire, oreilles, cornes, crâne.
- **Les autres parties** sont chacun des sous-arbres qui pendent du chemin de la colonne, avec toute leur descendance : une patte avec ses doigts, une aile avec ses plumes ou ses doigts, la queue.

Une patte ne peut donc pas sortir avec le haut d'un parent et le bas d'un autre, ce qui ferait patchwork. Une découpe plus fine, aux branchements de chaînes, aurait isolé les doigts des pattes et les oreilles de la tête.

**Une partie se mélange par rapport à son point d'attache** (mon choix). Ses positions sont la moyenne pondérée, par les poids de la partie, des géométries des membres **relativement à leur attache**. Le résultat est ensuite accroché à l'attache du corps de l'enfant. Pas de mise à l'échelle supplémentaire : une tête surtout crocodile garde sa taille de tête de crocodile mélangée, sur un cou surtout girafe.

Un mélange en positions absolues aurait posé la tête là où se trouve celle du crocodile, loin du bout du cou de la girafe, avec un os étiré entre les deux. À dose de hasard nulle, les deux formules donnent le même résultat, donc l'équivalence avec la fusion à deux parents tient.

**Symétrie** (mon choix) : deux parties qui se correspondent en miroir gauche/droite (même attache, géométries symétriques en Z) partagent le même tirage. Les deux ailes restent ainsi de la même taille.

**Poids d'une partie** pour un tirage de graine `s` : `w'_i ∝ w_i · exp(σ ε_i)`, renormalisés à une somme de 1.
- `ε_i` est un nombre aléatoire normal, fixé par la graine, la partie et le parent.
- `σ` est la **dose de hasard** (mon choix de valeur par défaut : 0.8).
- Propriétés voulues :
  - `σ = 0` redonne les poids globaux ;
  - un parent à 0 % ne contribue jamais ;
  - à graine fixe, les poids de partie varient continûment avec les poids globaux, donc un curseur reste continu ;
  - en moyenne sur les tirages, chaque parent garde à peu près sa part.

**Code de forme** : mélange des codes des N parents selon les **poids globaux** (et non ceux des parties), renormalisé (`‖z‖ = Σ w_i ‖z_i‖`). Chaque code est lu sur le nuage de son parent après effacement de ses parties, à leur présence dans l'enfant. Le bruit de départ dépend de la graine.

**Recette rejouable** : parents (UUID), poids globaux, graine et dose. Le script l'affiche, et la planche la donne en titre.

### 3.3 Le mode aléatoire

**Tirage** (mes choix) :
- **Nombre de parents** : 2, 3 ou 4, avec la même probabilité.
- **Parents** : tirés dans le jeu de test, avec trois contraintes :
  - tous différents ;
  - au plus un humanoïde, puisque le catalogue est à 70 % animal ;
  - aucune créature dont le nuage tombe hors de la sphère unité ou dont l'orientation est marquée douteuse dans le cache, quand l'information existe.
- **Poids** : tirage de Dirichlet(1, …, 1).
- **Graine** : tirée elle aussi.

Le mode affiche la recette complète pour qu'on puisse la rejouer ou la retoucher en mode choisi.

### 3.4 Le script et la planche

On étend `scripts/chimera_plates.py`, ou on crée un script voisin si c'est plus clair.

**Planche « choisie » (`docs/axl/chimera_n.png`).**
- Lignes : 3 ou 4 mélanges composés à la main à partir des créatures des planches de candidats, par exemple chien + oiseau + abeille, girafe + poisson + crocodile, et un quatuor.
- Colonnes, pour chaque ligne :
  - chaque parent généré sur son vrai squelette ;
  - puis 4 tirages (graines différentes) à la dose par défaut ;
  - puis 1 tirage à dose nulle.

**Planche « aléatoire » (`docs/axl/chimera_random.png`).** 8 recettes du mode aléatoire. Pour chacune : les parents en petit, puis l'enfant, avec la recette en titre.

**Mesures (`docs/axl/chimera_n.json`)** :
- **Part perçue de chaque parent** : `p_i ∝ 1/d_i`, normalisée à une somme de 1, où `d_i` est la distance de Chamfer de l'enfant au parent i généré sur son vrai squelette. C'est la généralisation de `d_B/(d_A+d_B)`.
  - Sur les recettes aléatoires (au moins 30 pour la mesure, même si la planche n'en montre que 8), on rapporte la corrélation entre poids globaux et parts perçues.
  - Sur les tirages d'une même recette, on rapporte l'écart des parts perçues : c'est l'effet visible du hasard.
- **Continuité** : pour chaque mélange choisi, à graine fixe, les poids glissent d'un parent à l'autre par pas de 0.1 ; on rapporte le plus grand saut rapporté au saut médian, comme à deux parents.
- **Temps** de fusion et de génération.

Le compte rendu va dans une nouvelle section de `docs/resultats.md`.

## 4. Buts, non-buts, anti-buts

**Buts :**
- Fusionner N parents (testé jusqu'à 4) en quelques millisecondes, avec une topologie indépendante des poids et des tirages.
- Avec deux parents et une dose nulle, retrouver exactement la fusion actuelle.
- Des tirages visiblement différents pour une même recette, qui restent des créatures cohérentes.
- Un mode aléatoire qui produit une recette rejouable.

**Non-buts :**
- La visionneuse, et tout entraînement.
- La somme de vitesses sur plusieurs codes, et le calendrier de code.
- Corriger les limites connues de la fusion à deux parents (serpent face à quadrupède, membres que les deux parents atteignent en sautant le tronc). Elles restent ce qu'elles sont, et le compte rendu les signale si elles pèsent davantage à N parents.

**Anti-buts :**
- Une partie coupée entre deux parents (le haut d'une patte d'un parent, le bas d'un autre), ou deux ailes de tailles différentes.
- Un parent à 0 % qui se voit quand même.
- Un enfant qui change de topologie quand on bouge un pourcentage ou qu'on relance le tirage.
- Une recette qu'on ne peut pas rejouer à l'identique.

## 5. Contraintes

Celles du prototype à deux parents :
- le Python de `.venv` ;
- le modèle `appendage_v1` ;
- `chimera.py` en numpy et scipy seulement, pour rester portable en JS ;
- les os d'appendice jamais retirés en silence ;
- des règles identiques pour tous les mélanges ;
- les temps rapportés ;
- le travail sur une branche dédiée, partant de `feat/bone-fields`.

## 6. Laissé au constructeur

- La structure de données du squelette commun, et la façon de généraliser les chaînes virtuelles à N parents, dans le respect de l'équivalence du §3.1.
- La détection des paires en miroir.
- La composition exacte des mélanges choisis, et la mise en page des planches.
- La valeur de `σ`, si 0.8 donne des tirages trop sages ou trop chaotiques sur la planche. Un seul réglage pour tous les mélanges.

## 7. Risques

- **Le squelette commun grossit avec N.** Chaque parent ajoute ses chaînes non appariées, et un quatuor peut dépasser 200 articulations, soit bien plus que les rigs d'entraînement. On surveille la densification comme à deux parents (le parent généré sur le squelette de l'enfant à poids 1), ainsi que la mémoire et le temps de génération.
- **Le code de forme compte peu** (planche à deux parents). La variété entre tirages viendra surtout du squelette, ce qui est voulu ici.
- **L'appariement à un squelette commun dépend de l'ordre des parents.** Changer l'ordre de la liste peut changer l'enfant. C'est le prix d'une topologie indépendante des poids ; le compte rendu montre un exemple avec l'ordre inversé.
- **Les parties à faible poids s'accumulent.** À 4 parents, beaucoup de petites parties propres à un seul parent peuvent donner un aspect hérissé. Si c'est le cas, une courbe de présence (par exemple `p²`) se règle dans le script.
