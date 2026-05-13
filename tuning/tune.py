import json
import os
import optuna
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from pipeline.ingest import load_data
from pipeline.preprocess import preprocess

optuna.logging.set_verbosity(optuna.logging.WARNING)

BEST_PARAMS_PATH = "models/best_params.json"


def objective(trial, X_train, y_train) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 10.0, log=True),
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
        "verbosity": 0,
    }
    model = XGBRegressor(**params)
    cv = cross_val_score(
        model, X_train, y_train,
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    return float(-cv.mean())


def run_tuning(n_trials: int = 50, csv_path: str = "data/raw/housing.csv"):
    """
    Run Optuna search with n_trials. Saves best params to models/best_params.json.
    Typical runtime: ~5–10 minutes for 50 trials.
    """
    print(f"\n=== Optuna Hyperparameter Tuning — {n_trials} trials ===\n")
    df = load_data(csv_path)
    data = preprocess(df)

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective(trial, data["X_train"], data["y_train"]),
        n_trials=n_trials,
        show_progress_bar=True
    )

    best = study.best_params
    best_value = study.best_value

    os.makedirs("models", exist_ok=True)
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(best, f, indent=2)

    print(f"\n✓ Best CV RMSE : {best_value:.5f}")
    print(f"✓ Best params saved → {BEST_PARAMS_PATH}")
    print(f"  {json.dumps(best, indent=2)}")
    return best


if __name__ == "__main__":
    run_tuning(n_trials=50)
