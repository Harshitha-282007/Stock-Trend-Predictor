from __future__ import annotations

import pickle

import pandas as pd

from .config import DEFAULT_PERIOD, DEFAULT_SYMBOL, MODELS_DIR, PLOTS_DIR, PROCESSED_DIR, RAW_DIR, XGBOOST_THRESHOLD
from .data import download_stock_data
from .features import FEATURE_COLUMNS, engineer_features
from .modeling import (
    build_tuned_xgboost_model,
    chronological_split,
    evaluate_predictions,
    predict_probabilities,
    predict_with_threshold,
)
from .plotting import plot_confusion_matrix, plot_feature_importance, plot_price_trend


def _ensure_directories() -> None:
    for directory in [RAW_DIR, PROCESSED_DIR, MODELS_DIR, PLOTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)



def run_pipeline(symbol: str = DEFAULT_SYMBOL, period: str = DEFAULT_PERIOD) -> dict:
    _ensure_directories()

    raw_data = download_stock_data(symbol=symbol, period=period)
    raw_path = RAW_DIR / f"{symbol}_{period}_raw.csv"
    raw_data.to_csv(raw_path, index=False)

    feature_frame = engineer_features(raw_data)
    processed_path = PROCESSED_DIR / f"{symbol}_{period}_features.csv"
    feature_frame.to_csv(processed_path, index=False)

    plot_price_trend(feature_frame, PLOTS_DIR / f"{symbol}_{period}_trend.png")

    X = feature_frame[FEATURE_COLUMNS]
    y = feature_frame["Target"]
    split_data = chronological_split(X, y)

    final_model_name = "XGBoost Tuned"

    validation_model = build_tuned_xgboost_model()
    validation_model.fit(split_data.X_train, split_data.y_train)
    validation_predictions = predict_with_threshold(
        validation_model,
        split_data.X_validation,
        XGBOOST_THRESHOLD,
    )
    validation_probabilities = predict_probabilities(validation_model, split_data.X_validation)
    validation_metrics = evaluate_predictions(split_data.y_validation, validation_predictions, validation_probabilities)

    final_model = build_tuned_xgboost_model()
    combined_features = pd.concat([split_data.X_train, split_data.X_validation], axis=0)
    combined_target = pd.concat([split_data.y_train, split_data.y_validation], axis=0)
    final_model.fit(combined_features, combined_target)

    test_predictions = predict_with_threshold(final_model, split_data.X_test, XGBOOST_THRESHOLD)
    test_probabilities = predict_probabilities(final_model, split_data.X_test)
    test_metrics = evaluate_predictions(split_data.y_test, test_predictions, test_probabilities)


    model_path = MODELS_DIR / f"{symbol}_{period}_xgboost_tuned.pkl"
    with model_path.open("wb") as model_file:
        pickle.dump(final_model, model_file)

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        PLOTS_DIR / f"{symbol}_{period}_confusion_matrix.png",
        f"{symbol} - {final_model_name} Test Confusion Matrix",
    )

    feature_importance_saved = plot_feature_importance(
        final_model,
        FEATURE_COLUMNS,
        PLOTS_DIR / f"{symbol}_{period}_feature_importance.png",
        f"{symbol} - {final_model_name} Feature Importance",
    )

    summary = {
        "symbol": symbol,
        "period": period,
        "raw_rows": len(raw_data),
        "feature_rows": len(feature_frame),
        "best_model": final_model_name,
        "threshold": XGBOOST_THRESHOLD,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
        "model_path": str(model_path),
        "feature_importance_saved": feature_importance_saved,
    }

    print("Final Stock Trend Predictor")
    print(f"Symbol: {symbol}")
    print(f"History: {period}")
    print(f"Rows downloaded: {len(raw_data)}")
    print(f"Rows after feature engineering: {len(feature_frame)}")
    print(f"Final model: {final_model_name}")
    print(f"Threshold: {XGBOOST_THRESHOLD:.2f}")
    print(f"Validation ROC AUC: {validation_metrics['roc_auc']:.4f}")
    print(f"Validation Precision: {validation_metrics['precision']:.4f}")
    print(f"Validation Recall: {validation_metrics['recall']:.4f}")
    print("Validation Confusion Matrix:")
    print(validation_metrics['confusion_matrix'])

    print(f"Test ROC AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    print("Test Confusion Matrix:")
    print(test_metrics['confusion_matrix'])
    print("Test Classification Report:")
    print(test_metrics['classification_report'])

    return summary