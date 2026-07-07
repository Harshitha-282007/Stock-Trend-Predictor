from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "xgboost is required for the conservative final model. Install dependencies with `pip install -r requirements.txt`."
    ) from exc

from .config import RANDOM_STATE, TRAIN_RATIO, VALIDATION_RATIO, TUNED_XGBOOST_PARAMS, XGBOOST_THRESHOLD

@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


def chronological_split(features: pd.DataFrame, target: pd.Series) -> SplitData:
    total_rows = len(features)
    train_end = int(total_rows * TRAIN_RATIO)
    validation_end = train_end + int(total_rows * VALIDATION_RATIO)

    X_train = features.iloc[:train_end].copy()
    y_train = target.iloc[:train_end].copy()

    X_validation = features.iloc[train_end:validation_end].copy()
    y_validation = target.iloc[train_end:validation_end].copy()

    X_test = features.iloc[validation_end:].copy()
    y_test = target.iloc[validation_end:].copy()

    return SplitData(X_train, X_validation, X_test, y_train, y_validation, y_test)



def build_tuned_xgboost_model() -> XGBClassifier:
    """Return an XGBClassifier constructed with the tuned hyperparameters.

    This model is intended for comparison alongside the conservative baseline.
    """
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        **TUNED_XGBOOST_PARAMS,
    )


def predict_probabilities(model: BaseEstimator, features: pd.DataFrame) -> pd.Series:
    probabilities = model.predict_proba(features)[:, 1]
    return pd.Series(probabilities, index=features.index)


def predict_with_threshold(model: BaseEstimator, features: pd.DataFrame, threshold: float) -> pd.Series:
    probabilities = model.predict_proba(features)[:, 1]
    return pd.Series((probabilities >= threshold).astype(int), index=features.index)

def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series, y_proba: pd.Series | None = None) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, target_names=["DOWN", "UP"], zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics

