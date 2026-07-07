from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"

DEFAULT_SYMBOL = "MSFT"
DEFAULT_PERIOD = "10y"
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# Tuned conservative threshold from the hyperparameter tuning notebook / saved params
XGBOOST_THRESHOLD = 0.51

# Tuned final model params (from the Optuna notebook)
TUNED_XGBOOST_PARAMS = {
    "max_depth": 4,
    "learning_rate": 0.27061586619399197,
    "n_estimators": 295,
    "min_child_weight": 15,
    "gamma": 4.413557609706871,
    "subsample": 0.6229506846457977,
    "colsample_bytree": 0.4119914424892265,
    "reg_alpha": 0.0068989745679929665,
    "reg_lambda": 2.057089334013321,
}
