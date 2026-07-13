"""
preprocessing.py
------------------
Zero-Leakage Protocol utilities.

    * Stratified train/test split (preserves the extreme 99.83% / 0.17%
      class ratio in both partitions).
    * NEVER scale or SMOTE the full dataset before splitting - both must
      happen strictly inside the training fold. This module only exposes
      the split; scaling + SMOTE live inside the imblearn Pipeline objects
      built in `model_pipeline.py`, so they are automatically re-fit on
      every cross-validation fold and never see the held-out data.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COL = "Class"


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame, target_col: str = TARGET_COL):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Stratified 80/20 split so the test set keeps the same ~0.17% fraud rate
    as the full population - the "blind exam" must reflect real-world
    imbalance, not an artificially balanced one.
    """
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
