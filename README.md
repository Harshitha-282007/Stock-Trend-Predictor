# Stock Trend Predictor

Stock Trend Predictor is a small, self-contained pipeline that predicts whether a stock's
closing price will be higher or lower the next trading day. It downloads historical price
data from Yahoo Finance, engineers a set of technical-indicator features, trains an
XGBoost classifier with pre-tuned hyperparameters, and evaluates it on a chronologically
held-out test set.

The core pipeline (`src/stock_trend_predictor/`) is intentionally simple: one script
downloads data, one builds features, one trains and evaluates the model, and one produces
plots. Hyperparameter tuning is handled separately in a dedicated Jupyter notebook using
Optuna, so that the production pipeline stays fast and reproducible while the tuning
process remains fully documented and inspectable on its own.

This is a research/learning project for exploring next-day directional prediction on a
single ticker at a time — it is not a trading system, and no claims are made about
real-world trading profitability.

## Features

- Downloads historical OHLCV data for any ticker via `yfinance`.
- Engineers 19 technical-indicator features from price and volume (moving averages,
  RSI, MACD, ATR, Bollinger %B, momentum, volatility, and lagged returns).
- Defines a binary next-day direction target (`UP` / `DOWN`).
- Performs a chronological (non-shuffled) 70/15/15 train/validation/test split.
- Trains an `XGBClassifier` using hyperparameters selected offline via Optuna.
- Applies a configurable probability threshold (rather than the default 0.5) for
  converting predicted probabilities into UP/DOWN decisions.
- Reports accuracy, precision, recall, F1, a confusion matrix, a full classification
  report, and ROC-AUC on both the validation and test sets.
- Saves the raw data, engineered features, trained model, and diagnostic plots to disk.
- Includes a separate offline notebook that performs two-stage, walk-forward
  cross-validated hyperparameter search with Optuna.
- Includes a standalone diagnostic script that compares a manually-chosen baseline
  XGBoost configuration against the Optuna-tuned configuration on the held-out test set.

## Project Structure

```
.
├── main.py                                  # Entry point — runs the full pipeline
├── requirements.txt
├── notebooks/
│   └── xgboost_hyperparameter_tuning_improved.ipynb   # Optuna tuning notebook
├── scripts/
│   └── eval_tuned_models.py                 # Baseline vs. tuned params comparison (diagnostic only)
├── src/
│   └── stock_trend_predictor/
│       ├── __init__.py
│       ├── config.py                        # Paths, split ratios, tuned hyperparameters, threshold
│       ├── data.py                          # Yahoo Finance download
│       ├── features.py                     # Technical-indicator feature engineering
│       ├── modeling.py                      # Split, train, predict, evaluate
│       ├── pipeline.py                      # Orchestrates the end-to-end run
│       └── plotting.py                      # Price trend, confusion matrix, feature importance
├── data/
│   ├── raw/                                 # Downloaded OHLCV data (CSV)
│   └── processed/                           # Feature-engineered datasets (CSV)
├── models/                                  # Saved trained model(s) and tuned params (pickle/JSON)
└── plots/                                   # Generated PNG figures
```

## How it Works

The end-to-end flow, as implemented in `pipeline.run_pipeline()`:

```
Download stock data (yfinance)
        ↓
Save raw CSV to data/raw/
        ↓
Feature Engineering (19 technical indicators + target)
        ↓
Save processed CSV to data/processed/
        ↓
Plot price trend (Close, MA5, MA20) → plots/
        ↓
Chronological 70/15/15 Train / Validation / Test split
        ↓
Train XGBoost (tuned params) on Train set
        ↓
Predict + evaluate on Validation set (threshold-based)
        ↓
Retrain XGBoost (tuned params) on Train + Validation combined
        ↓
Predict + evaluate on Test set (threshold-based, evaluated once)
        ↓
Save trained model → models/*.pkl
        ↓
Plot confusion matrix and feature importance → plots/
        ↓
Print summary (rows, metrics, confusion matrices, classification report)
```

`main.py` simply adds `src/` to the Python path and calls `run_pipeline()` with its
default arguments (`DEFAULT_SYMBOL`, `DEFAULT_PERIOD` from `config.py`).

## Feature Engineering

All features are computed in `features.engineer_features()` from daily OHLCV data, sorted
chronologically. Rows with `NaN` values introduced by rolling windows (and the final row,
whose target is undefined) are dropped before the feature set is returned.

| Feature | Description |
|---|---|
| `Daily_Return` | Percent change in `Close` from the previous day. |
| `MA5` / `MA20` | 5-day and 20-day simple moving averages of `Close`. |
| `MA5_to_MA20` | Ratio of `MA5` to `MA20`, minus 1 (short/long trend divergence). |
| `Price_to_MA20` | `Close` relative to `MA20`, minus 1. |
| `Lag1_Return` / `Lag2_Return` / `Lag3_Return` | `Daily_Return` shifted back 1, 2, and 3 days. |
| `Volatility_5d` | Rolling 5-day standard deviation of `Daily_Return`. |
| `Volume_Change` | Percent change in `Volume` from the previous day (infinities replaced with `NaN`). |
| `RSI_14` | 14-day Relative Strength Index computed from average gains/losses; defined as 100 when average loss is 0. |
| `MACD` | Difference between the 12-day and 26-day exponential moving averages of `Close`. |
| `MACD_Signal` | 9-day EMA of `MACD`. |
| `MACD_Hist` | `MACD` minus `MACD_Signal`. |
| `ATR_14` | 14-day Average True Range, based on the rolling mean of the daily true range (high–low, high–prev.close, low–prev.close). |
| `Volume_Ratio` | Current `Volume` divided by its 5-day moving average. |
| `ROC_10` | 10-day rate of change of `Close` (percent change over 10 periods; infinities replaced with `NaN`). |
| `BB_Position` | Position of `Close` within its 20-day Bollinger Bands (%B), based on `MA20` ± 2 standard deviations. |
| `High_Low_Range` | Daily `(High − Low)` normalized by `Close`. |

**Target:** `Target = 1` if the next day's `Close` is higher than the current day's
`Close`, otherwise `0` (`frame["Close"].shift(-1) > frame["Close"]`). This is a purely
directional, single-step-ahead binary label.

## Model

- **Algorithm:** `XGBClassifier` from the `xgboost` library, with `objective="binary:logistic"`,
  `eval_metric="logloss"`, and `tree_method="hist"`.
- **Prediction target:** next-day price direction (UP = 1, DOWN = 0), as defined above.
- **Hyperparameters:** the production pipeline uses a fixed set of tuned hyperparameters
  stored in `config.TUNED_XGBOOST_PARAMS`, produced offline by the Optuna tuning notebook
  (see below):

  | Hyperparameter | Value |
  |---|---|
  | `max_depth` | 4 |
  | `learning_rate` | ≈ 0.2706 |
  | `n_estimators` | 295 |
  | `min_child_weight` | 15 |
  | `gamma` | ≈ 4.4136 |
  | `subsample` | ≈ 0.6230 |
  | `colsample_bytree` | ≈ 0.4120 |
  | `reg_alpha` | ≈ 0.0069 |
  | `reg_lambda` | ≈ 2.0571 |

  `random_state` is fixed via `config.RANDOM_STATE` (`42`) for reproducibility.

- **Decision threshold:** predictions are made by comparing the model's predicted
  probability of the `UP` class against `config.XGBOOST_THRESHOLD` (`0.51`), rather than
  the default 0.5 cutoff.

### How the hyperparameters were tuned

`notebooks/xgboost_hyperparameter_tuning_improved.ipynb` performs the tuning process that
produced `TUNED_XGBOOST_PARAMS` and `XGBOOST_THRESHOLD`. It is an offline, notebook-only
process — it is not run as part of `main.py` and requires `optuna` as an additional
dependency (installed inside the notebook via `%pip install optuna`). Its process, as
implemented:

1. **Rebuilds the same feature set** using `data.download_stock_data` and
   `features.engineer_features`, then applies the same `modeling.chronological_split`
   (70/15/15) used in production. Only the **train + validation** portion is used for
   tuning; the test set is never touched until final evaluation.
2. **Hybrid objective:** each candidate hyperparameter configuration is scored using
   5-fold walk-forward cross-validation (`sklearn.model_selection.TimeSeriesSplit`,
   `gap=1` to avoid the 1-row target leakage created by the `shift(-1)` target). For each
   fold, the notebook computes:
   - **ROC-AUC** (threshold-independent ranking quality), and
   - a **conservative score** — the best Wilson lower-bound precision found across a grid
     of thresholds (0.50–0.72), subject to a minimum recall constraint of 0.15.

   These are combined per-trial as `objective_score = 0.6 * mean_cv_auc + 0.4 * mean_cv_conservative_score`,
   with any configuration whose mean CV ROC-AUC falls below 0.50 rejected outright
   (score forced to 0.0).
3. **Two-stage search:** Stage 1 runs 100 Optuna trials (TPE sampler, `MedianPruner`)
   over a broad, manually specified hyperparameter search space. Stage 2 narrows that
   space around the top-performing Stage 1 trials and runs 50 additional trials.
4. **Shortlisting:** the top 5 trials (by hybrid score) across both stages are refit on
   the train split and compared on the validation split (ROC-AUC, precision, recall, F1,
   conservative score) before the final configuration is chosen.
5. **Threshold selection:** using the selected model's validation-set probabilities, the
   notebook sweeps the same threshold grid and picks the threshold that maximizes Wilson
   lower-bound precision subject to the minimum recall constraint — this produced the
   `0.51` threshold used in `config.py`.
6. **Final test evaluation:** the selected model is refit on train + validation and
   evaluated exactly once on the untouched test set.
7. **Artifacts saved:** the notebook writes `<symbol>_<period>_xgboost_tuned_params.json`
   (hyperparameters, threshold, objective weights, CV settings, and shortlist comparison)
   and `<symbol>_<period>_xgboost_tuned.pkl` (the fitted model) to `models/`.

The repository's `config.py` values are the result of this process for the default
symbol/period. Re-running the notebook with different data will produce different
hyperparameters and thresholds, which would need to be copied into `config.py` to affect
the production pipeline.

## Evaluation

- **Split:** `modeling.chronological_split` divides the engineered feature set by row
  index (no shuffling) into 70% train, 15% validation, 15% test, preserving time order —
  appropriate for time-series data where shuffling would leak future information.
- **Two-stage training in the pipeline:**
  1. A model is trained on the train split only and evaluated on validation (using the
     tuned hyperparameters and `XGBOOST_THRESHOLD`).
  2. A second model is trained on train + validation combined and evaluated once on the
     held-out test split — this is the model that gets saved to disk.
- **Metrics** (`modeling.evaluate_predictions`), computed for both validation and test:
  - Accuracy, precision, recall, F1 (`zero_division=0`)
  - A full `classification_report` with `DOWN` / `UP` class labels
  - A confusion matrix
  - ROC-AUC, computed from predicted probabilities (when provided)
- **Thresholding:** class predictions are derived by comparing predicted probability of
  `UP` to `XGBOOST_THRESHOLD` (`predict_with_threshold`), not the default 0.5 cutoff used
  by `model.predict()`.
- **Standalone comparison script:** `scripts/eval_tuned_models.py` independently retrains
  a manually-chosen "baseline" `XGBClassifier` configuration and the Optuna-tuned
  configuration (loaded from the saved JSON, or falling back to `config.py` defaults),
  and compares them on the test set at multiple thresholds using accuracy, precision,
  recall, F1, a Wilson-lower-bound "conservative score", and number of predicted trades.
  This script is explicitly diagnostic — its docstring notes it "does not touch
  production artifacts."

## Generated Outputs

Running the pipeline populates the following directories (paths shown for the default
`MSFT` / `10y` configuration):

```
data/
├── raw/
│   └── MSFT_10y_raw.csv              # Downloaded OHLCV data
└── processed/
    └── MSFT_10y_features.csv         # Engineered features + Target

models/
└── MSFT_10y_xgboost_tuned.pkl        # Final model (trained on train+validation), pickled

plots/
├── MSFT_10y_trend.png                # Close price with MA5/MA20 overlay
├── MSFT_10y_confusion_matrix.png     # Test-set confusion matrix (DOWN/UP)
└── MSFT_10y_feature_importance.png   # Feature importances of the final model (if available)
```

The Optuna notebook additionally writes `<symbol>_<period>_xgboost_tuned_params.json`
and `<symbol>_<period>_xgboost_tuned.pkl` to `models/` when run. Note that
`plot_feature_importance` only produces a plot if the fitted estimator exposes a
`feature_importances_` attribute (true for `XGBClassifier`).

The repository may contain additional saved artifacts under `models/` and `plots/` beyond
those listed above, reflecting separate pipeline or notebook runs (e.g. different
symbols/periods, or earlier tuning iterations).

## Installation

```bash
git clone <this-repository-url>
cd <repository-directory>
pip install -r requirements.txt
```

To also run the hyperparameter tuning notebook, install Optuna as well (it is not listed
in `requirements.txt`):

```bash
pip install optuna
```

## Usage

Run the full pipeline from the project root:

```bash
python main.py
```

This downloads data for the default symbol/period (`MSFT`, `10y`), engineers features,
trains and evaluates the tuned XGBoost model, and saves the artifacts and plots described
above. The script prints a summary to the console, including:

```
Final Stock Trend Predictor
Symbol: MSFT
History: 10y
Rows downloaded: <n>
Rows after feature engineering: <n>
Final model: XGBoost Tuned
Threshold: 0.51
Validation ROC AUC: <value>
Validation Precision: <value>
Validation Recall: <value>
Validation Confusion Matrix:
<matrix>
Test ROC AUC: <value>
Test Precision: <value>
Test Recall: <value>
Test Confusion Matrix:
<matrix>
Test Classification Report:
<report>
```

To run the baseline-vs-tuned comparison separately:

```bash
python scripts/eval_tuned_models.py
```

To reproduce or re-run the hyperparameter search, open
`notebooks/xgboost_hyperparameter_tuning_improved.ipynb` in Jupyter.

## Configuration

All configurable values live in `src/stock_trend_predictor/config.py`:

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_SYMBOL` | `"MSFT"` | Ticker symbol passed to `run_pipeline()` by default. |
| `DEFAULT_PERIOD` | `"10y"` | History window passed to `yfinance.download`. |
| `RANDOM_STATE` | `42` | Random seed used by the XGBoost model. |
| `TRAIN_RATIO` | `0.70` | Fraction of rows used for training. |
| `VALIDATION_RATIO` | `0.15` | Fraction of rows used for validation. |
| `TEST_RATIO` | `0.15` | Fraction of rows used for testing. |
| `XGBOOST_THRESHOLD` | `0.51` | Probability threshold for classifying `UP` vs `DOWN`. |
| `TUNED_XGBOOST_PARAMS` | (see Model section) | XGBoost hyperparameters selected via the Optuna tuning notebook. |

`config.py` also derives filesystem paths (`DATA_DIR`, `RAW_DIR`, `PROCESSED_DIR`,
`MODELS_DIR`, `PLOTS_DIR`) relative to the project root, which are created automatically
by the pipeline if they don't already exist.

## Dependencies

From `requirements.txt`:

- `yfinance` — downloading historical stock price data
- `pandas` — data manipulation and CSV I/O
- `numpy` — numerical computation
- `matplotlib` — plotting (price trend, confusion matrix, feature importance)
- `scikit-learn` — evaluation metrics and chronological/time-series utilities
- `xgboost` — the gradient-boosted tree classifier used for prediction

Additionally, the hyperparameter tuning notebook depends on `optuna` and `scipy`
(`scipy.stats.norm`, used for the Wilson lower-bound calculation), neither of which is
currently pinned in `requirements.txt`.

## Future Improvements

- Add `optuna` and `scipy` to `requirements.txt` if the tuning notebook and diagnostic
  script are intended to be run out of the box.
- Add automated tests for the feature engineering and evaluation functions.
- Extend `run_pipeline()` to accept command-line arguments (symbol, period, threshold)
  instead of relying solely on `config.py` defaults.
- Support multi-symbol or portfolio-level evaluation, rather than one ticker at a time.
- Track experiment history (metrics per run) rather than overwriting artifacts for the
  same symbol/period.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.