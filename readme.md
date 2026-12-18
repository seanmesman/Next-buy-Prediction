# NextBuy

Data analysis and machine learning on 13.7 million grocery order lines, to understand when and what customers buy and to predict a customer's buying profile.

![Random Forest vs Logistic Regression](docs/model-comparison.png)

## Features

- Cleaning and merging of 5 CSV files (orders, products, aisles, departments, order lines) into one 13.7 M-row dataset saved as Parquet
- Exploratory analysis answering six business questions: when customers order, most reordered products, products to promote on Saturdays, largest aisles and departments, products bought with chocolate, order time vs basket size
- Buyer-profile classifier: predicts whether a customer is a "big" or "small" basket buyer from their order history (about 197,000 customers)
- Second model predicting whether a product will be among the first ones added to the basket, with a tuned decision threshold

## Results

| Task | Best model | Score on the test set |
|---|---|---|
| Buyer profile (big / small basket) | Random Forest | **92.5 % accuracy, F1 0.926** (Logistic Regression: 86.7 %) |
| Product among the first added to the basket | Gradient Boosting | ROC-AUC 0.746 (Random Forest: 0.733) |

## Tech stack

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · PyArrow · Jupyter

## Run locally

```bash
git clone https://github.com/seanmesman/Next-buy-Prediction.git
cd Next-buy-Prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The CSV files are not in the repository. Put `aisles.csv`, `departments.csv`, `products.csv`, `orders.csv` and `order_products.csv` in `datasets-project/datasets/`, then run the cells in order: the cleaning cells write `dataset_final.parquet`, which the analysis and model cells read.

## My part

Epitech team project. I did the data cleaning and merging, the exploratory analysis and the buyer-profile classifier (Random Forest vs Logistic Regression, feature engineering on order history). The basket-order model was built by a teammate.
