# NextBuy — Analyse et prédiction des comportements d'achat

Projet de data science sur des données réelles de commandes en ligne de supermarché (des millions de lignes, plusieurs centaines de milliers de clients). Objectif : transformer des données brutes en données exploitables, en tirer des enseignements métier, puis construire des modèles de machine learning capables de prédire le comportement des clients.

## Résultats clés

| Question | Modèle retenu | Résultat |
|---|---|---|
| Prédire le profil d'achat d'un client (petit / gros acheteur) à partir de son historique | Random Forest | **92,5 % d'accuracy, F1-score 0,93** (contre 86,7 % pour une régression logistique) |
| Prédire si un produit sera ajouté parmi les premiers du panier | Gradient Boosting | **ROC-AUC 0,75**, seuil de décision optimisé pour équilibrer précision et rappel |

## Questions métier traitées

- À quels moments les clients commandent-ils ?
- Quels produits ont la plus forte probabilité d'être recommandés ?
- Quels produits mettre en avant le samedi ?
- Quels rayons et départements contiennent le plus (ou le moins) de produits ?
- Quels produits sont souvent achetés avec le chocolat ?
- Existe-t-il un lien entre l'heure de commande et la taille du panier ?
- Peut-on prédire si un produit sera ajouté parmi les premiers articles du panier ?
- Peut-on prédire le profil d'achat d'un client à partir de son historique ?

## Méthodologie

1. **Préparation des données** : fusion des 5 fichiers CSV (commandes, produits, rayons, départements, contenus de commande), traitement des valeurs manquantes et des doublons, normalisation des types.
2. **Analyse exploratoire** : statistiques sur les habitudes d'achat, visualisations (Matplotlib, Seaborn), identification des produits clés et des tendances.
3. **Modélisation** : au moins deux modèles entraînés, évalués et comparés pour chaque question prédictive (Random Forest, Gradient Boosting, régression logistique, LightGBM), avec pipelines scikit-learn (imputation + classifieur) et gestion du déséquilibre des classes.

## Stack technique

Python 3.12 · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · LightGBM · PyArrow · Jupyter Notebook

## Lancer le projet

```bash
git clone https://github.com/PoulpeHumide/Next-buy-Prediction.git
cd Next-buy-Prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Les jeux de données (`aisles.csv`, `departments.csv`, `products.csv`, `orders.csv`, `order_products.csv`) sont à placer dans `datasets-project/datasets/`.

## Structure

```
├── notebook.ipynb      # Analyse complète, visualisations et modèles
├── requirements.txt
└── readme.md
```

## Auteur

Sean Mesman — étudiant en 2e année à Epitech Toulouse (développement web, data et IA).
Projet réalisé dans le cadre du Bachelor Epitech.
