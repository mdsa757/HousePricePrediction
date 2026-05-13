import numpy as np
import joblib
import json
import os
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_XGB_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
}

BEST_PARAMS_PATH = "models/best_params.json"
MODEL_PATH = "models/house_price_model.pkl"
LOWER_PATH = "models/house_price_lower.pkl"
UPPER_PATH = "models/house_price_upper.pkl"


def _load_best_params() -> dict:
    """Load Optuna-tuned params if available, else use defaults."""
    if os.path.exists(BEST_PARAMS_PATH):
        with open(BEST_PARAMS_PATH) as f:
            params = json.load(f)
        params["random_state"] = 42
        params["n_jobs"] = -1
        params["tree_method"] = "hist"
        return params
    return DEFAULT_XGB_PARAMS


def train_models(data: dict) -> dict:
    """
    Train primary + lower + upper quantile XGBoost models.
    Saves all three to models/.

    Args:
        data: output dict from preprocess()

    Returns:
        dict with keys: primary, lower, upper (fitted XGBRegressor objects)
    """
    os.makedirs("models", exist_ok=True)

    X_train = data["X_train"]
    y_train = data["y_train"]
    params = _load_best_params()

    # --- Primary model (point estimate) ---
    primary = XGBRegressor(**params)
    primary.fit(X_train, y_train)
    joblib.dump({
        "model": primary,
        "scaler": data["scaler"],
        "feature_names": data["feature_names"],
    }, MODEL_PATH)
    print(f"✓ Primary model saved → {MODEL_PATH}")

    # --- Lower quantile model (q=0.10) ---
    lower_params = {**params, "objective": "reg:quantileerror", "quantile_alpha": 0.10}
    lower = XGBRegressor(**lower_params)
    lower.fit(X_train, y_train)
    joblib.dump(lower, LOWER_PATH)
    print(f"✓ Lower quantile model saved → {LOWER_PATH}")

    # --- Upper quantile model (q=0.90) ---
    upper_params = {**params, "objective": "reg:quantileerror", "quantile_alpha": 0.90}
    upper = XGBRegressor(**upper_params)
    upper.fit(X_train, y_train)
    joblib.dump(upper, UPPER_PATH)
    print(f"✓ Upper quantile model saved → {UPPER_PATH}")

    return {"primary": primary, "lower": lower, "upper": upper}


def load_model_bundle() -> dict:
    """
    Load all three models from disk.
    Raises FileNotFoundError if models have not been trained yet.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run: python run_training.py"
        )
    bundle = joblib.load(MODEL_PATH)
    bundle["lower"] = joblib.load(LOWER_PATH)
    bundle["upper"] = joblib.load(UPPER_PATH)
    return bundle
