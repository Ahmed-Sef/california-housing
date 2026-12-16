# Californie : prédire le prix des logements

Projet de machine learning (régression) : à partir des caractéristiques d'un quartier californien, prédire la valeur médiane des maisons. Il applique la démarche complète : exploration, préparation avec un pipeline, comparaison de modèles, réglage par validation croisée, évaluation détaillée.

## Question

Peut-on prédire la valeur médiane des maisons d'un quartier (en dollars) à partir de son revenu médian, de l'âge des maisons, du nombre de pièces, de la population et de la localisation ?

## Données

Recensement californien de **1990** : 20 640 quartiers, 10 colonnes (fichier public tiré du dépôt `ageron/handson-ml`).
- **Une ligne = un quartier**, pas une maison ; les prix sont de 1990.
- 207 valeurs manquantes dans `total_bedrooms`.
- **965 quartiers ont un prix plafonné à 500 001 $** : leur vrai prix est plus élevé.
- Aucun doublon.

## Méthode

1. **Exploration** : distribution des prix, corrélations, relation revenu/prix, carte des prix (longitude / latitude).
2. **Nouvelles colonnes** : pièces par foyer, chambres par pièce, personnes par foyer.
3. **Séparation** : 80 % train / 20 % test (`random_state=0`).
4. **Pipeline de préparation** (appris sur le train seulement) : médiane pour les manquants, `StandardScaler` pour les nombres, encodage one-hot de `ocean_proximity`.
5. **Modèles** : référence (toujours la moyenne), régression linéaire, Ridge, forêt aléatoire.
6. **Réglage** : `GridSearchCV` (validation croisée à 3 plis, MAE) sur `max_depth` et `max_features` de la forêt.
7. **Évaluation** : MAE, R², erreurs par zone et sur les prix plafonnés, importance des colonnes.

## Ce que l'exploration montre

![Exploration](figures/exploration.png)

- Le **revenu médian** est la colonne la plus liée au prix (corrélation 0,688).
- Les quartiers de l'intérieur des terres (`INLAND`) coûtent en moyenne environ la moitié des autres (124 805 $ contre 240 000 à 260 000 $).
- La carte montre des prix élevés le long de la côte, surtout autour de San Francisco et de Los Angeles.

## Résultats (jeu de test, 4 128 quartiers)

| Modèle | MAE train | MAE test | R² test |
|---|---|---|---|
| Référence (toujours la moyenne) | 91 378 | 90 713 | 0,000 |
| Régression linéaire | 49 121 | 48 880 | 0,646 |
| Ridge (alpha=1) | 49 124 | 48 881 | 0,646 |
| Forêt aléatoire (réglages par défaut) | 12 075 | 32 302 | 0,815 |
| **Forêt réglée (GridSearchCV)** | 11 836 | **31 688** | **0,824** |

Meilleurs réglages : `max_depth=None`, `max_features=0.5` (MAE en validation croisée : 33 048).

![Évaluation](figures/evaluation.png)

## Conclusions

- La **forêt aléatoire réduit l'erreur d'un tiers** par rapport à la régression linéaire (32 302 $ contre 48 880 $) : le lien entre position et prix n'est pas une droite.
- **Le réglage apporte un petit gain** (environ 600 $, soit 2 %). Limiter la profondeur des arbres à 10 est nettement moins bon (MAE de validation croisée autour de 36 000 $).
- **Le plafond de 500 001 $ pèse sur l'erreur** : sur les 181 quartiers plafonnés du test, la MAE est de 73 901 $ (prédiction moyenne : 426 100 $), contre 29 753 $ pour les 3 947 autres.
- Colonnes les plus utilisées par la forêt : `median_income` (0,371), `ocean_proximity_INLAND` (0,161). Une importance élevée ne prouve pas une cause.

## Limites

- Données de 1990 : les prix n'ont aucun rapport avec ceux d'aujourd'hui.
- Un quartier n'est pas une maison : le modèle ne prédit pas le prix d'un logement précis.
- Un seul découpage train/test : les petites différences (quelques centaines de dollars) ne sont pas fiables.
- Avec `random_state=42`, les 207 valeurs manquantes tombaient toutes dans le test, ce qui empêchait d'entraîner correctement le remplissage ; le découpage utilise donc `random_state=0`.
- Grille de réglage volontairement petite (6 combinaisons).

## Lancer le projet

```bash
pip install -r requirements.txt
python housing.py
```

Il faut une connexion internet (le fichier est téléchargé depuis GitHub). La recherche de réglages prend 1 à 3 minutes. Les graphiques sont sauvegardés dans `figures/`.