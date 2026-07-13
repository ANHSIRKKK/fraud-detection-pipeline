"""
model_pipeline.py
-------------------
Constructs the two leak-free pipelines from the brief:

    Linear pipeline (Logistic Regression):
        StandardScaler -> SMOTE -> LogisticRegression
        (Scaling matters: regularization penalties are distorted by
         large transaction-amount variance without it.)

    Ensemble pipeline (Random Forest):
        SMOTE -> RandomForestClassifier
        (Tree splits are ordinal / scale-invariant, so no scaler is needed.)

Both use `imblearn.pipeline.Pipeline` (NOT `sklearn.pipeline.Pipeline`) so
that SMOTE's `fit_resample` is correctly applied ONLY to the training fold
during cross-validation, and is a no-op at `.predict()` time.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def build_logistic_regression_pipeline() -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )


def build_random_forest_pipeline() -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "classifier",
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            ),
        ]
    )


# GridSearchCV parameter grids. `smote__k_neighbors` and the classifier's own
# hyperparameters are tuned holistically inside the same grid, so every
# candidate configuration resamples correctly within each CV fold.
LOGISTIC_REGRESSION_PARAM_GRID = {
    "smote__k_neighbors": [3, 5],
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
}

RANDOM_FOREST_PARAM_GRID = {
    "smote__k_neighbors": [3, 5],
    "classifier__n_estimators": [150],
    "classifier__max_depth": [10, None],
}
# For production use with more CPU cores available, widen the grid, e.g.:
# RANDOM_FOREST_PARAM_GRID = {
#     "smote__k_neighbors": [3, 5],
#     "classifier__n_estimators": [150, 300, 500],
#     "classifier__max_depth": [8, 16, None],
# }

PIPELINE_REGISTRY = {
    "logistic_regression": (build_logistic_regression_pipeline, LOGISTIC_REGRESSION_PARAM_GRID),
    "random_forest": (build_random_forest_pipeline, RANDOM_FOREST_PARAM_GRID),
}
