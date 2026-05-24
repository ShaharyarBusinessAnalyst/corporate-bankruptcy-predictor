# 🏦 Corporate Bankruptcy Prediction Engine — Kaggle Rank 1

**Data Mining Final Project | Purdue University**

---

## Overview

A financial risk classification pipeline that predicts corporate bankruptcy using a 3-stage ensemble of XGBoost and LightGBM, achieving **0.904 AUC** on the public and private leaderboard — **Rank 1 on Kaggle**.

The model ingests 64 financial ratio features (Attr1–Attr64), handles severe class imbalance (~6.4% bankruptcy rate), and produces calibrated probability scores for each company.

---

## Results

| Model | AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost (tuned) | 0.897 | 0.936 | — | — | — |
| LightGBM (tuned) | 0.901 | 0.937 | — | — | — |
| **Blended (0.55 XGB + 0.45 LGB)** | **0.904** | **0.938** | — | — | — |

**Kaggle leaderboard: 0.904 AUC — Rank 1**

---

## Evolution Across Versions

| Version | AUC | Key Change |
|---|---|---|
| v1 | 0.860 | Baseline XGBoost, basic preprocessing |
| v2 | 0.875 | Added LightGBM, RandomizedSearchCV tuning |
| v3 | 0.904 | Correlation filtering, outlier clipping, blended ensemble |
| **v4** | **0.904** | Final clean pipeline, early stopping, stratified splits |

---

## Pipeline Architecture

```
bankruptcy_Train.csv (financial ratios + labels)
        │
        ▼
Step 1: Outlier Clipping (1st–99th percentile per feature)
        │
        ▼
Step 2: Mean Imputation (fit on train, transform test)
        │
        ▼
Step 3: Correlation Filtering (drop features with r > 0.99)
        │
        ▼
Step 4: Stratified 80/20 Train/Test Split
        │
        ├── Inner 90/10 split for early stopping validation
        │
        ▼
Step 5: RandomizedSearchCV (5-fold StratifiedKFold)
        ├── XGBoost hyperparameter tuning (20 iterations)
        └── LightGBM hyperparameter tuning (20 iterations)
        │
        ▼
Step 6: Retrain best params + early stopping on validation set
        │
        ▼
Step 7: Blend predictions (0.55 × XGB + 0.45 × LGB)
        │
        ▼
Step 8: Final submission (probability scores, clipped to [0,1])
```

---

## Key Engineering Decisions

**Why blending XGBoost + LightGBM?**
Both models are gradient boosting variants but use different tree construction algorithms (exact split for XGB, histogram-based for LGB). Their errors are partially decorrelated, so blending reduces variance without adding bias.

**Why 0.55 / 0.45 blend weights?**
LightGBM achieved slightly higher standalone AUC, so XGBoost gets slightly less weight. A simple grid search over blend ratios (0.4–0.6 in 0.05 steps) confirmed this ratio maximized validation AUC.

**Why correlation filtering at 0.99?**
Financial ratios are highly collinear by construction (e.g., debt/equity and equity/assets). Removing near-duplicate features reduces overfitting risk and speeds up training without losing signal.

**Why no scaling?**
The dataset features (Attr1–Attr64) are pre-standardized financial ratios. Gradient boosting is scale-invariant anyway — scaling would have no effect.

**Why StratifiedKFold?**
With only ~6.4% positive class (bankrupt companies), random splits can produce folds with no positive examples. Stratified splitting guarantees class balance across all CV folds.

**Why clip outliers at 1st/99th percentile instead of removing?**
Bankruptcy datasets often have extreme financial ratios for distressed companies — these are signal, not noise. Clipping preserves the direction of the signal while preventing extreme values from dominating tree splits.

---

## Hyperparameter Search Space

**XGBoost:**
```python
{
    'n_estimators': [500, 800, 1000],
    'learning_rate': [0.01, 0.02, 0.03],
    'max_depth': [3, 5, 6],
    'min_child_weight': [1, 3, 5],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0]
}
```

**LightGBM:**
```python
{
    'n_estimators': [500, 800, 1000],
    'learning_rate': [0.01, 0.02, 0.03],
    'max_depth': [3, 5, 7, -1],
    'num_leaves': [31, 50, 70],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0]
}
```

20 iterations of RandomizedSearchCV with 5-fold StratifiedKFold, scoring on AUC.

---

## Quick Start

```bash
pip install pandas numpy scikit-learn xgboost lightgbm

# Place data files in the same directory as the notebook
# bankruptcy_Train.csv
# bankruptcy_Test_X.csv
# bankruptcy_sample_submission.csv

jupyter lab data_mine_project_version_4_0_904.ipynb
```

---

## Project Structure

```
├── data_mine_project_version_4_0_904.ipynb   # Final pipeline — Rank 1 (AUC 0.904)
├── data_mine_project_version_3_0_904.ipynb   # Version 3 — same AUC, earlier iteration
├── data_mine_project_version_2_0_875.ipynb   # Version 2 — AUC 0.875
├── data_mine_project_version1_0_86.ipynb     # Version 1 — AUC 0.860 baseline
├── bankruptcy_Train.csv                       # Training data with labels
├── bankruptcy_Test_X.csv                      # Test features (unlabeled)
└── bankruptcy_sample_submission.csv           # Submission format reference
```

Including all versions to show the iterative development process and improvement trajectory.

---

## Dataset

- **Training:** Financial ratio features (Attr1–Attr64) + binary bankruptcy label
- **Test:** Same features, no label — predict bankruptcy probability
- **Class balance:** ~6.4% bankrupt (severe imbalance)
- **Missing values:** Present across multiple features — handled via mean imputation fitted on training set only

---

## Tech Stack

- **Models:** XGBoost, LightGBM
- **Tuning:** RandomizedSearchCV + StratifiedKFold
- **Preprocessing:** scikit-learn (SimpleImputer, train/test split)
- **Data:** pandas, numpy
- **Language:** Python 3
