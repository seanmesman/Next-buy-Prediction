# NextBuy 

## Project Overview

NextBuy is a data analysis project based on real-world grocery ordering data from millions of customers.
The goal is to transform uncleaned raw data into clean and useable data to view paterns and create predictive models

Each customer can place one or more orders. Each order contains one or more products.
Products are grouped into aisles, and aisles are grouped into departments.

---

## Business Questions

This project aims to answer the following questions:

1. **When do customers usually order?**
2. **Which products have the highest probability of being reordered?**
3. **Which products should be emphasized on Saturdays?**
4. **Which aisles and departments have the most (or least) products?**
5. **What other products do customers frequently order with chocolate?**
6. **Is there a relationship between the time of order and the cart size?**
7. **Can we predict whether a product will be added to the shopping cart among the first items?**
8. **Can we predict the purchase profile of a client from his history?**
---


## Setup

### 1. Clone the repository
```bash
git clone https://github.com/EpitechBachelorPromo2028/B-DAT-201-TLS-2-1-nextbuy-7.git
cd B-DAT-201-TLS-2-1-nextbuy-7
```

### 2. Create a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate        
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```


### 4. Run the notebook
```bash
jupyter notebook 
```

---

##  Project Structure
```
├── notebook.ipynb           
├── requirements.txt        
├── README.md                   
├── .gitignore                  
└── datasets-project/
    └── datasets/              
        ├── aisles.csv
        ├── departments.csv
        ├── products.csv
        ├── orders.csv
        └── order_products.csv
```

---

## Methodology

### 1. Data Preprocessing
- Loading and merging the 5 CSV files into a single DataFrame
- Cleaning missing values and duplicates
- Standardizing column types and text formats

### 2. Exploratory Data Analysis
- Statistical analysis of ordering behavior
- Data visualizations using matplotlib
- Identification of key products and shopping patterns

### 3. Predictive Models
- At least 2 ML models built, trained, evaluated and compared
- Target variable: `reordered` (binary classification)

---

## Tech Stack

| Tool | Usage |
|---|---|
| Python 3.12 | Main language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Machine learning and model evaluation |
| LightGBM | Gradient boosting model |
| PyArrow | Parquet file support and columnar data handling |
| Jupyter Notebook | Interactive analysis |

---

## Model Structure

1. **Random Forest Classifier AND Gradient Boosting Classifier for seventh question**

```python
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        min_samples_split=20,
    ))
])
model2 = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=400,
        max_depth=4,
        min_samples_split=20,
        random_state=42,
    ))
])
```
2. **Random Forest Classifier AND Logistic Regression for eighth question**

```python
rf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=10, n_jobs=-1, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
```
---