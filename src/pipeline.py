"""
pipeline.py
-----------
End-to-end orchestrator for the Fraud Detection Pipeline.

    1. Stratified train/test split (80/20), preserving the 0.17% fraud rate
       in BOTH partitions.
    2. For each candidate model (Logistic Regression, Random Forest):
         - Build an imblearn.pipeline.Pipeline (scaler + SMOTE + classifier)
         - Tune with GridSearchCV using stratified 5-fold CV, scoring on
           ROC-AUC (never accuracy) - SMOTE is re-fit fresh on every
           training fold only, so validation folds never see synthetic data.
         - Refit the best estimator and evaluate ONCE on the held-out,
           still-imbalanced test set.
    3. Report Precision / Recall / F1 / ROC-AUC / Average-Precision and the
       confusion matrix for every model, then save the best overall model.

Usage:
    python src/pipeline.py --input data/raw/credit_card_transactions.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from evaluation import evaluate_model, metrics_to_frame
from model_pipeline import PIPELINE_REGISTRY
from preprocessing import load_data, split_features_target, stratified_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_pipeline(input_path: Path, output_dir: Path, cv_folds: int = 5) -> None:
    print(f"[INPUT] Loading data from {input_path}")
    df = load_data(str(input_path))
    print(f"  shape: {df.shape}   fraud rate: {df['Class'].mean() * 100:.3f}%")

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2)
    print(
        f"\n[SPLIT] train={X_train.shape[0]:,} (fraud={y_train.mean()*100:.3f}%)  "
        f"test={X_test.shape[0]:,} (fraud={y_test.mean()*100:.3f}%)"
    )
    print("  -> Stratified split preserves the real-world imbalance in both partitions.")
    print("  -> SMOTE has NOT been applied yet. It will only ever touch X_train, inside CV folds.")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    results = {}
    fitted_models = {}

    for name, (builder, param_grid) in PIPELINE_REGISTRY.items():
        print(f"\n[MODEL] {name}")
        pipeline = builder()
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",   # never accuracy
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        print(f"  best CV ROC-AUC: {search.best_score_:.4f}")
        print(f"  best params: {search.best_params_}")

        best_model = search.best_estimator_
        metrics = evaluate_model(best_model, X_test, y_test)
        print(
            f"  TEST  precision={metrics['precision']:.4f}  recall={metrics['recall']:.4f}  "
            f"f1={metrics['f1']:.4f}  roc_auc={metrics['roc_auc']:.4f}"
        )
        print(f"  confusion matrix [[TN, FP], [FN, TP]] = {metrics['confusion_matrix']}")

        results[name] = metrics
        fitted_models[name] = best_model

    comparison = metrics_to_frame(results)
    print("\n[COMPARISON]")
    print(comparison.to_string())

    best_name = comparison["roc_auc"].idxmax()
    print(f"\n[BEST MODEL] {best_name} (highest test ROC-AUC)")

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "model_comparison.csv")

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_models[best_name], models_dir / "best_fraud_model.joblib")

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OUTPUT] Saved comparison table -> {output_dir / 'model_comparison.csv'}")
    print(f"[OUTPUT] Saved best model       -> {models_dir / 'best_fraud_model.joblib'}")


def main():
    parser = argparse.ArgumentParser(description="Leak-free Fraud Detection Pipeline")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "credit_card_transactions.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    run_pipeline(args.input, args.output_dir, args.cv_folds)


if __name__ == "__main__":
    sys.exit(main())
