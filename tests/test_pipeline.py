"""
Unit tests for the fraud-detection pipeline.
Run with: pytest -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import split_features_target, stratified_split
from model_pipeline import (
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
)
from evaluation import evaluate_model, metrics_to_frame


@pytest.fixture
def imbalanced_df():
    rng = np.random.default_rng(0)
    n_legit, n_fraud = 980, 20
    legit = rng.normal(0, 1, size=(n_legit, 5))
    fraud = rng.normal(2.0, 1, size=(n_fraud, 5))
    X = np.vstack([legit, fraud])
    y = np.array([0] * n_legit + [1] * n_fraud)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 6)])
    df["Class"] = y
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


def test_stratified_split_preserves_ratio(imbalanced_df):
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2)
    assert abs(y_train.mean() - y.mean()) < 0.01
    assert abs(y_test.mean() - y.mean()) < 0.02
    assert len(X_train) + len(X_test) == len(X)


def test_logistic_regression_pipeline_fits_and_predicts(imbalanced_df):
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.3)
    pipe = build_logistic_regression_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    assert len(preds) == len(X_test)
    assert proba.shape == (len(X_test), 2)


def test_random_forest_pipeline_fits_and_predicts(imbalanced_df):
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.3)
    pipe = build_random_forest_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert set(np.unique(preds)).issubset({0, 1})


def test_smote_only_touches_training_fold(imbalanced_df):
    """
    The imblearn Pipeline's fit_resample must only run during .fit(), and
    .predict()/.transform() on test data must return the ORIGINAL number
    of rows (i.e. SMOTE is a no-op at inference time).
    """
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.3)
    pipe = build_logistic_regression_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert len(preds) == len(X_test)  # not inflated by resampling


def test_evaluate_model_returns_expected_keys(imbalanced_df):
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.3)
    pipe = build_logistic_regression_pipeline()
    pipe.fit(X_train, y_train)
    metrics = evaluate_model(pipe, X_test, y_test)
    for key in ["precision", "recall", "f1", "roc_auc", "average_precision", "confusion_matrix"]:
        assert key in metrics
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_metrics_to_frame_shapes_correctly(imbalanced_df):
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.3)
    pipe = build_logistic_regression_pipeline()
    pipe.fit(X_train, y_train)
    metrics = evaluate_model(pipe, X_test, y_test)
    frame = metrics_to_frame({"logistic_regression": metrics})
    assert "logistic_regression" in frame.index
    for col in ["precision", "recall", "f1", "roc_auc", "average_precision"]:
        assert col in frame.columns


def test_no_accuracy_metric_reported(imbalanced_df):
    """The evaluation module must never report plain accuracy as a metric."""
    X, y = split_features_target(imbalanced_df)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.3)
    pipe = build_random_forest_pipeline()
    pipe.fit(X_train, y_train)
    metrics = evaluate_model(pipe, X_test, y_test)
    assert "accuracy" not in metrics
