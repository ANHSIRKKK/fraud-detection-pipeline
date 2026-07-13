# Supervised Learning — Fraud Detection Pipeline

> Project 2 of the Data Science Industrial Training Kit — a leak-free, imbalance-aware
> classification pipeline that identifies fraudulent transactions with algorithmic precision.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)](tests/)

## 🎯 Goal

Machine learning models are inherently lazy: when legitimate transactions represent over
99.83% of total volume, naive global-error-minimization drives a model to simply predict
"Legitimate" every time — scoring 99.83% accuracy while catching **zero** fraud. This project
builds and tunes a classification model to catch the rare 0.17%, using:

- ✅ **SMOTE** (Synthetic Minority Over-sampling) to handle extreme class imbalance
- ✅ **Logistic Regression** and **Random Forest**, trained via Scikit-Learn
- ✅ Strict **Precision, Recall, and ROC-AUC** evaluation — accuracy is never reported
- ✅ A **zero-leakage** pipeline architecture (`imblearn.pipeline.Pipeline`, stratified splits,
  resampling that only ever touches the training fold)

## 🧱 Trap #1: The Illusion of Accuracy

| | Predicted Legitimate | Predicted Fraud |
|---|---|---|
| **Actual Legitimate** | True Negative | False Positive |
| **Actual Fraud** | **False Negative** ⚠️ | True Positive |

A model that classifies every transaction as legitimate achieves near-perfect accuracy while
resulting in catastrophic financial loss (100% False Negatives). This project discards
accuracy entirely in favor of:

| Metric | Formula | Question it answers |
|---|---|---|
| **Precision** | `TP / (TP + FP)` | When we flag fraud, are we right? (minimizes false declines) |
| **Recall** | `TP / (TP + FN)` | Did we catch all the fraud? (missing fraud = direct financial loss) |
| **ROC-AUC** | area under ROC curve | Can the model separate the legitimate distribution from the fraud distribution overall? |

## 🧱 Trap #2: The Data Leakage Catastrophe

Applying SMOTE (or a scaler) to the *entire* dataset before splitting into train/test means
the test set is evaluated on synthetic data that already "knows" the training answers —
inflating every metric with a false sense of confidence.

**This project never does that.** Instead:

```
Raw Imbalanced Data → Stratified Split → [ Scaler(if LR) → SMOTE → Model ]  → GridSearchCV → Final Evaluation
                                          └────────── imblearn Pipeline ──────────┘
                                          (re-fit fresh on every CV training fold only)
```

- `sklearn.pipeline.Pipeline` **fails silently** here — it expects a `transform()` method that
  only modifies `X`, so a resampler that also modifies `y` is ignored or crashes.
- `imblearn.pipeline.Pipeline` is the production standard: it natively supports `fit_resample`,
  correctly modifying both `X` and `y` strictly on the training fold.

## 🏗️ Architecture

```
├── src/
│   ├── generate_raw_data.py   # Synthetic fraud dataset (mirrors 0.17% real-world rate)
│   ├── preprocessing.py       # Stratified split (Zero-Leakage Protocol entrypoint)
│   ├── model_pipeline.py      # imblearn Pipelines: Scaler+SMOTE+LR, and SMOTE+RandomForest
│   ├── evaluation.py          # Precision/Recall/F1/ROC-AUC — accuracy is never reported
│   └── pipeline.py            # Orchestrator: GridSearchCV -> evaluate -> save best model
├── notebooks/
│   └── 01_fraud_detection_pipeline.ipynb   # Full walkthrough with plots & threshold tuning
├── tests/
│   └── test_pipeline.py       # Unit tests for every stage, incl. a leakage regression test
├── models/                    # Saved best model (best_fraud_model.joblib)
├── data/
│   ├── raw/                   # Synthetic raw transactions
│   └── processed/             # Model comparison table + metrics.json
└── reports/figures/           # Class distribution, ROC/PR curves, confusion matrices
```

### Choosing the prediction engine

| Model | Speed & Interpretability | Scaling Sensitivity | Decision Boundary |
|---|---|---|---|
| Logistic Regression | High (coefficient transparency) | **Fatal without a scaler** — regularization penalties are distorted by large transaction-amount variance | Linear |
| Random Forest | Slower (ensemble logic), moderate interpretability | **Immune** — splits are ordinal feature partitions, invariant to scale | Highly complex, non-linear |

### The Golden Rule of Validation

Never expose the validation fold to scaling or resampling. `GridSearchCV` safely applies
SMOTE inside every fold calculation, for every hyperparameter combination — including SMOTE's
own `k_neighbors` — ensuring zero leakage during hyperparameter tuning.

## 🚀 Quickstart

```bash
# 1. Clone and set up environment
git clone https://github.com/<your-username>/fraud-detection-pipeline.git
cd fraud-detection-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate the synthetic raw dataset
python src/generate_raw_data.py

# 3. Run the full leak-free training + evaluation pipeline
python src/pipeline.py

# 4. Run the test suite
pytest -v

# 5. (Optional) Explore the notebook
jupyter notebook notebooks/01_fraud_detection_pipeline.ipynb
```

### Example pipeline output

```
[INPUT] Loading data from data/raw/credit_card_transactions.csv
  shape: (15000, 23)   fraud rate: 0.167%

[SPLIT] train=12,000 (fraud=0.167%)  test=3,000 (fraud=0.167%)
  -> Stratified split preserves the real-world imbalance in both partitions.
  -> SMOTE has NOT been applied yet. It will only ever touch X_train, inside CV folds.

[MODEL] logistic_regression
  best CV ROC-AUC: 0.8262
  best params: {'classifier__C': 0.01, 'smote__k_neighbors': 5}
  TEST  precision=0.0214  recall=0.8000  f1=0.0417  roc_auc=0.9310

[MODEL] random_forest
  best CV ROC-AUC: 0.9198
  best params: {'classifier__max_depth': 10, 'classifier__n_estimators': 150, 'smote__k_neighbors': 5}
  TEST  precision=0.0000  recall=0.0000  f1=0.0000  roc_auc=0.9594

[COMPARISON]
                     precision  recall      f1  roc_auc  average_precision
model
random_forest           0.0000     0.0  0.0000   0.9594             0.0261
logistic_regression     0.0214     0.8  0.0417   0.9310             0.4674

[BEST MODEL] random_forest (highest test ROC-AUC)
```

### 💡 The most important lesson in this repo

Notice that **Random Forest wins on ROC-AUC (0.96) yet catches zero fraud at the default 0.5
probability threshold.** ROC-AUC measures ranking ability across *all* thresholds — it does not
guarantee that the default cutoff is a good operating point for a 0.17%-prevalence problem.
The notebook's threshold-tuning section (`notebooks/01_fraud_detection_pipeline.ipynb`, §8)
scans the Precision-Recall curve and selects a deliberate operating threshold instead of
blindly trusting `.predict()`'s default 0.5 cutoff — exactly the kind of judgment call a real
fraud team has to make explicitly.

## 🧪 Testing

```bash
pytest -v
```

Covers: stratified-split ratio preservation, both pipelines fitting/predicting correctly, a
regression test confirming SMOTE never inflates the test set size (i.e., it never touches
inference-time data), evaluation metric shape/bounds, and an explicit assertion that
**accuracy is never reported**.

## 🔑 Key Skills Demonstrated

Classification algorithms · Scikit-Learn pipelines · `imbalanced-learn` (SMOTE) · imbalanced
data handling · `GridSearchCV` hyperparameter tuning · leak-free cross-validation design ·
Precision/Recall/ROC-AUC evaluation · threshold tuning · unit testing

## 📌 Notes

- The raw dataset (`data/raw/credit_card_transactions.csv`) is synthetically generated by
  `src/generate_raw_data.py` with a fixed random seed, mirroring the structure (`Time`, `V1..V20`,
  `Amount`, `Class`) and exact ~0.17% fraud rate of the classic real-world benchmark referenced
  in the training brief, without needing to download or redistribute that dataset.
- Dataset size and the Random Forest hyperparameter grid are intentionally modest so the full
  pipeline runs in a couple of minutes on a single CPU core; widen `RANDOM_FOREST_PARAM_GRID`
  in `src/model_pipeline.py` if you have more cores available.
- The fraud/legitimate class separation is deliberately made only moderately easy, so metrics
  are realistic (not a trivial 100% split) and the ROC-AUC vs. threshold lesson holds.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---
*Built as part of the Data Science Industrial Training Kit, Batch 2026.*
