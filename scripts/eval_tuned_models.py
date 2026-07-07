"""Compare the original manually-chosen XGBoost params against the Optuna-tuned params
on the held-out test set. Purely diagnostic - does not touch production artifacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from xgboost import XGBClassifier

# Make src importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_trend_predictor.config import (
    DEFAULT_SYMBOL,
    DEFAULT_PERIOD,
    RANDOM_STATE,
    MODELS_DIR,
    TUNED_XGBOOST_PARAMS,
    XGBOOST_THRESHOLD,
)
from stock_trend_predictor.data import download_stock_data
from stock_trend_predictor.features import FEATURE_COLUMNS, engineer_features
from stock_trend_predictor.modeling import chronological_split, evaluate_predictions

# Original manually-chosen params, kept only as a reference point for this comparison
BASELINE_PARAMS = {
    "max_depth": 5,
    "learning_rate": 0.10,
    "n_estimators": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma": 1,
}


def load_tuned_params(symbol: str, period: str) -> tuple[dict, float, Path | None]:
    """Load Optuna-tuned params/threshold from disk, falling back to config defaults."""
    params_path = MODELS_DIR / f"{symbol}_{period}_xgboost_tuned_params.json"
    if params_path.exists():
        data = json.loads(params_path.read_text())
        params = data.get("params", TUNED_XGBOOST_PARAMS)
        threshold = data.get("recommended_threshold", XGBOOST_THRESHOLD)
        return params, threshold, params_path
    return TUNED_XGBOOST_PARAMS, XGBOOST_THRESHOLD, None


def wilson_lower_bound(successes: int, n: int, confidence: float = 0.95) -> float:
    if n == 0:
        return 0.0
    z = norm.ppf(1 - (1 - confidence) / 2)
    phat = successes / n
    denom = 1 + (z ** 2) / n
    center = phat + (z ** 2) / (2 * n)
    margin = z * np.sqrt((phat * (1 - phat) + (z ** 2) / (4 * n)) / n)
    return max(0.0, (center - margin) / denom)


def extended_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict:
    y_pred = (proba >= threshold).astype(int)
    metrics = evaluate_predictions(y_true, pd.Series(y_pred, index=y_true.index))

    tp = int(((y_pred == 1) & (y_true.to_numpy() == 1)).sum())
    n_trades = int(y_pred.sum())
    conservative_score = wilson_lower_bound(tp, n_trades) if n_trades else 0.0

    return {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "conservative_score": round(conservative_score, 4),
        "n_trades": n_trades,
    }


def build_xgboost(params: dict) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        **params,
    )


def main() -> None:
    symbol = DEFAULT_SYMBOL
    period = DEFAULT_PERIOD

    tuned_params, recommended_threshold, params_path = load_tuned_params(symbol, period)
    print(f"Using tuned params from: {params_path if params_path else 'config defaults'}")
    print(f"Recommended threshold: {recommended_threshold}")

    raw_data = download_stock_data(symbol=symbol, period=period)
    feature_frame = engineer_features(raw_data)

    X = feature_frame[FEATURE_COLUMNS]
    y = feature_frame["Target"]
    split_data = chronological_split(X, y)

    combined_X = pd.concat([split_data.X_train, split_data.X_validation], axis=0)
    combined_y = pd.concat([split_data.y_train, split_data.y_validation], axis=0)

    baseline_final = build_xgboost(BASELINE_PARAMS)
    baseline_final.fit(combined_X, combined_y)
    baseline_proba_test = baseline_final.predict_proba(split_data.X_test)[:, 1]

    tuned_final = build_xgboost(tuned_params)
    tuned_final.fit(combined_X, combined_y)
    tuned_proba_test = tuned_final.predict_proba(split_data.X_test)[:, 1]

    final_comparison = pd.DataFrame(
        {
            f"Baseline @ {XGBOOST_THRESHOLD}": extended_metrics(split_data.y_test, baseline_proba_test, XGBOOST_THRESHOLD),
            f"Tuned @ {XGBOOST_THRESHOLD}": extended_metrics(split_data.y_test, tuned_proba_test, XGBOOST_THRESHOLD),
            f"Tuned @ {recommended_threshold} (own threshold)": extended_metrics(split_data.y_test, tuned_proba_test, recommended_threshold),
        }
    ).round(4)

    print("\nTEST SET (never used in tuning) — final comparison:\n")
    print(final_comparison)


if __name__ == "__main__":
    main()