# Credit Card Fraud Detection

Machine Learning (AIM3101) mini project — B.Tech CSE (AI&ML), Manipal University Jaipur.

Only 0.17% of card transactions are fraud, so a model that predicts "normal" every time is 99.8% accurate and useless. This project compares eight classifiers on the ULB credit card fraud dataset, handles the class imbalance properly, and picks a decision threshold based on business cost.

## What's inside

| Section | Syllabus topic |
|---|---|
| EDA and visualisation | Data visualization (Unit 1) |
| Holdout split, accuracy paradox | Holdout method, performance metrics |
| Class weights vs undersampling vs SMOTE | Data sampling techniques |
| Logistic regression from scratch (NumPy, gradient descent, L2 cost) | Gradient descent, ridge, logistic regression, cost functions |
| Logistic Regression, k-NN, Naive Bayes, Decision Tree, SVM, Random Forest, AdaBoost, XGBoost | Core classification + ensemble techniques |
| SVM kernel comparison (linear, poly, RBF, sigmoid) | Kernel functions |
| Stratified 5-fold cross-validation | K-fold cross-validation |
| Confusion matrices, precision, recall, F1, ROC and PR curves | Performance & evaluation of classifiers |
| Decision-tree validation curve | Bias–variance trade-off, underfitting/overfitting, model selection |
| XGBoost randomised search | Hyperparameter tuning |
| Threshold tuning (max F1 and minimum cost) | Precision–recall trade-off |
| Feature importance, PCA projection | Dimensionality reduction (PCA) |

## Setup (Windows)

1. **Get the data.** Download `creditcard.csv` from [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (free account needed), unzip it, and put it here:

   ```
   credit-card-fraud-detection/
   ├── data/
   │   └── creditcard.csv      <- 144 MB, not committed to git
   ├── fraud_detection.ipynb
   ├── requirements.txt
   └── README.md
   ```

2. **Install dependencies** (from this folder, in Command Prompt or PowerShell):

   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the notebook:**

   ```
   jupyter notebook fraud_detection.ipynb
   ```

   Then use *Kernel → Restart & Run All*. A full run can take anywhere from about 15 minutes to an hour depending on your CPU; the slowest parts are the 5-fold model comparison (Random Forest and AdaBoost), the XGBoost search and the out-of-fold threshold step. Close other heavy apps while it runs.

The notebook creates three folders:
- `figures/` — every plot as a PNG, ready for your presentation
- `results/` — CV, test-set and threshold comparison tables as CSV
- `models/fraud_xgb.joblib` — the tuned model and its chosen threshold

## Method notes

- **Main metric is PR-AUC (average precision).** ROC-AUC looks high for almost every model on imbalanced data; PR-AUC separates them.
- **No data leakage.** SMOTE and undersampling happen inside each CV fold through an `imblearn` pipeline, and the decision threshold is chosen from out-of-fold training predictions, never from the test set.
- **k-NN and SVM** are trained on a stratified 20% subsample of the training set because they scale poorly to 228k rows. This is marked in the results table (`train_rows`).
- **Cost model:** a missed fraud costs the transaction amount; a false alarm costs an assumed €5 for manual review. Change `REVIEW_COST` in Section 10 to explore other assumptions.

## Limitations

- Two days of 2013 data; a time-based split would better reflect real deployment where fraud patterns drift.
- `V1–V28` are anonymised PCA components, so features can't be explained in business terms.
- The review cost is an assumption.

## Dataset citation

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence and Data Mining (CIDM), 2015.
