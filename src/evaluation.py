"""
evaluation.py
--------------
"Discard Accuracy" - this module deliberately never reports plain accuracy
as a headline metric. It reports Precision, Recall, F1, ROC-AUC, and the
full confusion matrix, since a model that predicts "legitimate" every time
on a 99.83%-legitimate dataset would score 99.83% accuracy while catching
zero fraud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """Score a fitted pipeline on the untouched, still-imbalanced test set."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "average_precision": average_precision_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return metrics


def metrics_to_frame(results: dict) -> pd.DataFrame:
    """results: {model_name: metrics_dict} -> tidy comparison dataframe."""
    rows = []
    for name, m in results.items():
        rows.append(
            {
                "model": name,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "average_precision": m["average_precision"],
            }
        )
    return pd.DataFrame(rows).set_index("model").round(4)


def plot_confusion_matrix(model, X_test, y_test, ax=None, title: str = ""):
    disp = ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["Legitimate", "Fraud"], cmap="Blues", ax=ax
    )
    disp.ax_.set_title(title)
    return disp


def plot_roc_curve(model, X_test, y_test, ax=None, name: str = ""):
    return RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)


def plot_precision_recall_curve(model, X_test, y_test, ax=None, name: str = ""):
    return PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
