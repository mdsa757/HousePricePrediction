# House Price Prediction — V2 Implementation Handover
## Agent Build Document

**Version:** 2.0  
**Status:** Ready for Execution  
**Context:** V1 is complete. XGBoost was the best model (Test RMSE: 0.12853, R²: 0.8689).  
**Assets handed over:** This document + `housing.csv`  
**Objective:** Build a locally-runnable FastAPI backend with a web UI, SHAP explainability, hyperparameter tuning, and confidence intervals. No Docker. Runs on `http://localhost:8000`.

---

## 0. Rules Before You Write a Single Line

1. **Read this entire document first.** Every step has a hard dependency on the one before it.
2. **Never skip a verification step.** Each step ends with an exit condition. Do not proceed until it passes.
3. **Never use Docker, containers, or cloud services.** Everything runs on localhost only.
4. **The dataset is `housing.csv`** — place it at `data/raw/housing.csv` at the start. Do not fetch external data.
5. **XGBoost is the primary model** — it achieved the best V1 metrics and is the model served by the API.
6. **All random seeds fixed to `42`** for reproducibility.
7. **Commit after every verified step.**

---

## 1. V2 Goals

| Goal | Description |
|---|---|
| **G1** | Serve predictions via a REST API (`POST /api/predict`) running on `localhost:8000` |
| **G2** | Serve a web UI at `http://localhost:8000` — HTML form for inputting property features and displaying results |
| **G3** | Return SHAP feature contributions with every prediction |
| **G4** | Return a prediction confidence interval (10th–90th percentile range) alongside the point estimate |
| **G5** | Run hyperparameter tuning (Optuna) for XGBoost and save the best parameters |
| **G6** | All endpoints documented and testable via `/docs` (FastAPI auto-docs) |

---

## 2. Complete Project Structure

Build this exact structure. Do not deviate from file names — the wiring instructions reference them by name.

```
house-price-v2/
│
├── data/
│   └── raw/
│       └── housing.csv                  ← PROVIDED — copy here first
│
├── pipeline/
│   ├── __init__.py
│   ├── ingest.py                        ← load CSV
│   ├── features.py                      ← feature engineering
│   ├── preprocess.py                    ← clean, encode, split, scale
│   ├── train.py                         ← train XGBoost + quantile models
│   ├── evaluate.py                      ← metrics, plots
│   └── runner.py                        ← orchestrates full training pipeline
│
├── tuning/
│   ├── __init__.py
│   └── tune.py                          ← Optuna hyperparameter search
│
├── explainability/
│   ├── __init__.py
│   └── shap_explainer.py                ← SHAP TreeExplainer wrapper
│
├── api/
│   ├── __init__.py
│   ├── main.py                          ← FastAPI app, mounts routes + static
│   ├── schemas.py                       ← Pydantic input/output models
│   └── routes/
│       ├── __init__.py
│       ├── health.py                    ← GET /api/health
│       └── predict.py                   ← POST /api/predict
│
├── frontend/
│   └── index.html                       ← Single-file UI served by FastAPI
│
├── models/
│   ├── house_price_model.pkl            ← primary XGBoost pipeline (joblib)
│   ├── house_price_lower.pkl            ← 10th-percentile quantile model
│   ├── house_price_upper.pkl            ← 90th-percentile quantile model
│   └── best_params.json                 ← Optuna best hyperparameters
│
├── outputs/
│   ├── model_comparison.csv
│   ├── feature_importance.png
│   └── actual_vs_predicted.png
│
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py
│   ├── test_api.py
│   └── test_shap.py
│
├── requirements.txt
├── run_training.py                      ← CLI: runs full training + tuning
├── run_server.py                        ← CLI: starts FastAPI server
└── README_V2.md
```

---

## 3. Dependencies

### 3.1 Install Order

```bash
# Step 1 — Python version check (must be 3.10+)
python --version

# Step 2 — Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Step 3 — Install all dependencies in one shot
pip install fastapi==0.115.0 uvicorn==0.30.0 pydantic==2.7.0 \
    pandas==2.2.0 numpy==1.26.0 scikit-learn==1.4.0 \
    xgboost==2.0.3 shap==0.45.0 optuna==3.6.0 \
    matplotlib==3.8.0 seaborn==0.13.0 joblib==1.4.0 \
    python-multipart==0.0.9

# Step 4 — Freeze
pip freeze > requirements.txt
```

### 3.2 `requirements.txt` (exact pins)

```
fastapi==0.115.0
uvicorn==0.30.0
pydantic==2.7.0
pandas==2.2.0
numpy==1.26.0
scikit-learn==1.4.0
xgboost==2.0.3
shap==0.45.0
optuna==3.6.0
matplotlib==3.8.0
seaborn==0.13.0
joblib==1.4.0
python-multipart==0.0.9
pytest==8.2.0
httpx==0.27.0
```

### 3.3 Verify Installation

```python
# run this immediately after install — stop if any assertion fails
import fastapi, uvicorn, pydantic, pandas, numpy, sklearn, xgboost, shap, optuna, joblib
print("fastapi  ", fastapi.__version__)
print("xgboost  ", xgboost.__version__)
print("shap     ", shap.__version__)
print("optuna   ", optuna.__version__)
print("✓ All V2 dependencies verified")
```

---

## 4. Dataset Contract

**File:** `data/raw/housing.csv`  
**This is the Kaggle Ames Housing dataset.**

The pipeline must handle these columns. Any column not present is filled with its training-set median (handled in `preprocess.py`).

### Target Column
`SalePrice` — raw sale price in dollars. Log-transformed (`np.log1p`) before training. Reversed (`np.expm1`) before returning predictions.

### Feature Columns Used

| Column | Type | Notes |
|---|---|---|
| `GrLivArea` | int | Above-grade living area sq ft |
| `TotalBsmtSF` | float | Total basement sq ft |
| `1stFlrSF` | int | First floor sq ft |
| `2ndFlrSF` | int | Second floor sq ft |
| `OverallQual` | int | Overall material quality (1–10) |
| `OverallCond` | int | Overall condition (1–10) |
| `YearBuilt` | int | Original construction year |
| `YearRemodAdd` | int | Remodel year |
| `YrSold` | int | Year sold |
| `GarageArea` | float | Garage sq ft |
| `TotalBaths` | float | **Derived** — see features.py |
| `TotalSF` | float | **Derived** — see features.py |
| `HouseAge` | int | **Derived** — see features.py |
| `RemodelAge` | int | **Derived** — see features.py |
| `Neighborhood` | str | One-hot encoded |
| `BldgType` | str | One-hot encoded |
| `HouseStyle` | str | One-hot encoded |
| `ExterQual` | str | One-hot encoded |
| `KitchenQual` | str | One-hot encoded |

All other columns in the CSV that are not in this list are **dropped** in `preprocess.py` before training.

---

## 5. Backend Implementation — Step by Step

Build and verify each step before moving to the next.

---

### STEP 1 — Scaffold Directory Structure

```bash
mkdir -p data/raw data/processed models outputs tests pipeline tuning explainability api/routes frontend

touch pipeline/__init__.py pipeline/ingest.py pipeline/features.py
touch pipeline/preprocess.py pipeline/train.py pipeline/evaluate.py pipeline/runner.py
touch tuning/__init__.py tuning/tune.py
touch explainability/__init__.py explainability/shap_explainer.py
touch api/__init__.py api/main.py api/schemas.py
touch api/routes/__init__.py api/routes/health.py api/routes/predict.py
touch frontend/index.html
touch tests/__init__.py tests/test_pipeline.py tests/test_api.py tests/test_shap.py
touch run_training.py run_server.py requirements.txt README_V2.md
```

Copy `housing.csv` to `data/raw/housing.csv`.

**Exit condition:** `ls pipeline/` shows 7 files including `__init__.py`.

---

### STEP 2 — `pipeline/ingest.py`

**Responsibility:** Load `housing.csv` and return a raw, unmodified DataFrame.

```python
# pipeline/ingest.py
import pandas as pd
import logging

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["SalePrice", "GrLivArea", "OverallQual", "YearBuilt"]

def load_data(csv_path: str = "data/raw/housing.csv") -> pd.DataFrame:
    """
    Load the housing CSV. Validates required columns are present.
    Returns raw, unmodified DataFrame.
    Raises: FileNotFoundError if CSV not found.
             ValueError if required columns are missing.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    logger.info(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns from {csv_path}")
    return df
```

**Verification:**
```python
from pipeline.ingest import load_data
df = load_data()
assert df.shape[0] > 100, "Too few rows"
assert "SalePrice" in df.columns
print(f"✓ Loaded {df.shape[0]} rows")
```

---

### STEP 3 — `pipeline/features.py`

**Responsibility:** Create derived features. Must run on the full dataset BEFORE the train/test split.

```python
# pipeline/features.py
import pandas as pd

REQUIRED_COLS = ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
                 "YrSold", "YearBuilt", "YearRemodAdd",
                 "FullBath", "HalfBath"]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates derived features. Never mutates input — always works on a copy.
    Must be called before train/test split to avoid data leakage.
    """
    df = df.copy()

    # Total square footage — strongest price driver
    df["TotalSF"] = (
        df.get("TotalBsmtSF", 0).fillna(0)
        + df.get("1stFlrSF", 0).fillna(0)
        + df.get("2ndFlrSF", 0).fillna(0)
    )

    # Age at time of sale — newer = higher price
    df["HouseAge"] = df.get("YrSold", 2010).fillna(2010) - df.get("YearBuilt", 2000).fillna(2000)

    # Years since last remodel
    df["RemodelAge"] = df.get("YrSold", 2010).fillna(2010) - df.get("YearRemodAdd", 2000).fillna(2000)

    # Combined bathroom count (half baths count as 0.5)
    df["TotalBaths"] = (
        df.get("FullBath", 0).fillna(0)
        + df.get("HalfBath", 0).fillna(0) * 0.5
    )

    return df

def get_feature_names() -> list[str]:
    """Returns the list of all feature columns (derived + raw) used for training."""
    return [
        "GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
        "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
        "YrSold", "GarageArea", "TotalSF", "HouseAge",
        "RemodelAge", "TotalBaths",
        "Neighborhood", "BldgType", "HouseStyle", "ExterQual", "KitchenQual"
    ]
```

---

### STEP 4 — `pipeline/preprocess.py`

**Responsibility:** Impute → engineer features → drop unused columns → encode → split → scale. Returns training artifacts used for inference.

**Critical rules — enforced in code:**
- `engineer_features()` is called BEFORE the split
- `scaler.fit_transform(X_train)` ONLY — never `fit_transform(X_test)`
- `scaler.transform(X_test)` ONLY

```python
# pipeline/preprocess.py
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pipeline.ingest import load_data
from pipeline.features import engineer_features

NUMERIC_FEATURES = [
    "GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
    "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "YrSold", "GarageArea", "TotalSF", "HouseAge", "RemodelAge", "TotalBaths"
]

CATEGORICAL_FEATURES = [
    "Neighborhood", "BldgType", "HouseStyle", "ExterQual", "KitchenQual"
]

TARGET_COL = "SalePrice"


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    """
    Full preprocessing pipeline.

    Returns dict with keys:
        X_train, X_test  — np.ndarray (scaled)
        y_train, y_test  — np.ndarray (log-transformed)
        scaler           — fitted StandardScaler
        feature_names    — list[str] column order after encoding
    """
    df = engineer_features(df.copy())

    # --- Keep only known feature columns + target ---
    keep_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]
    available_cols = [c for c in keep_cols if c in df.columns]
    df = df[available_cols].copy()

    # --- Impute: numeric → median, categorical → mode ---
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # --- Target: log-transform ---
    y = np.log1p(df[TARGET_COL].values)
    df = df.drop(columns=[TARGET_COL])

    # --- One-hot encode categoricals ---
    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=False)
    feature_names = df.columns.tolist()

    X = df.values.astype(np.float64)

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # --- Scale: fit on train ONLY ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)          # NEVER fit_transform here

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
    }


def build_inference_input(
    input_dict: dict,
    feature_names: list[str],
    scaler: StandardScaler
) -> np.ndarray:
    """
    Converts a raw input dict from the API into a scaled numpy array
    ready for model.predict().

    - Missing numeric keys default to 0
    - Feature order matches training order (reindex by feature_names)
    """
    # Engineer features on the single-row DataFrame
    df = pd.DataFrame([input_dict])
    df = engineer_features(df)

    # One-hot encode categoricals
    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=False)

    # Reindex to match training columns exactly — fills missing with 0
    df = df.reindex(columns=feature_names, fill_value=0)

    X = df.values.astype(np.float64)
    return scaler.transform(X)
```

**Exit condition:**
```python
from pipeline.ingest import load_data
from pipeline.preprocess import preprocess
result = preprocess(load_data())
assert result["X_train"].shape[0] > 0
assert result["X_test"].shape[0] > 0
assert abs(result["X_test"].mean()) > 0.001, "Possible data leakage — X_test mean is ~0"
print(f"✓ Train: {result['X_train'].shape}, Test: {result['X_test'].shape}")
print(f"✓ Features: {len(result['feature_names'])}")
```

---

### STEP 5 — `pipeline/train.py`

**Responsibility:** Train the primary XGBoost model and two quantile models (for confidence intervals). Save all three as `.pkl` files.

**Three models trained:**
| Model | Purpose | File |
|---|---|---|
| Primary XGBoost | Point estimate | `models/house_price_model.pkl` |
| Lower quantile (q=0.10) | Lower bound of interval | `models/house_price_lower.pkl` |
| Upper quantile (q=0.90) | Upper bound of interval | `models/house_price_upper.pkl` |

```python
# pipeline/train.py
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
```

---

### STEP 6 — `pipeline/evaluate.py`

**Responsibility:** Compute metrics and generate plots for the training run.

```python
# pipeline/evaluate.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

os.makedirs("outputs", exist_ok=True)


def evaluate(model, data: dict) -> dict:
    """
    Evaluate primary model on test set.
    Returns dict: test_rmse, test_r2, cv_rmse, cv_std
    """
    X_test, y_test = data["X_test"], data["y_test"]
    y_pred = model.predict(X_test)

    test_rmse = root_mean_squared_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    # Cross-val on training data
    cv_scores = cross_val_score(
        model, data["X_train"], data["y_train"],
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    cv_rmse = float(-cv_scores.mean())
    cv_std = float(cv_scores.std())

    print(f"  Test RMSE : {test_rmse:.5f}")
    print(f"  Test R²   : {test_r2:.4f}")
    print(f"  CV RMSE   : {cv_rmse:.5f} ± {cv_std:.5f}")

    # Success criteria check
    if test_rmse < 0.15 and test_r2 > 0.85:
        print("  ✓ V2 success metrics achieved")
    else:
        print("  ⚠ Success metrics not met — consider running tuning/tune.py")

    return {
        "test_rmse": round(test_rmse, 5),
        "test_r2": round(test_r2, 4),
        "cv_rmse": round(cv_rmse, 5),
        "cv_std": round(cv_std, 5),
    }


def plot_feature_importance(model, feature_names: list[str], top_n: int = 15):
    importance = model.feature_importances_
    indices = np.argsort(importance)[-top_n:]
    plt.figure(figsize=(10, 6))
    plt.barh([feature_names[i] for i in indices], importance[indices])
    plt.xlabel("Feature Importance (gain)")
    plt.title("XGBoost — Top Feature Importances")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("✓ Saved outputs/feature_importance.png")


def plot_actual_vs_predicted(model, data: dict):
    y_pred = model.predict(data["X_test"])
    plt.figure(figsize=(7, 7))
    plt.scatter(data["y_test"], y_pred, alpha=0.3, s=10, color="steelblue")
    lim = [min(data["y_test"].min(), y_pred.min()),
           max(data["y_test"].max(), y_pred.max())]
    plt.plot(lim, lim, "r--", linewidth=1)
    plt.xlabel("Actual log(SalePrice)")
    plt.ylabel("Predicted log(SalePrice)")
    plt.title("Actual vs Predicted (Test Set)")
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
    plt.close()
    print("✓ Saved outputs/actual_vs_predicted.png")
```

---

### STEP 7 — `pipeline/runner.py`

**Responsibility:** Orchestrate full training pipeline end-to-end.

```python
# pipeline/runner.py
from pipeline.ingest import load_data
from pipeline.preprocess import preprocess
from pipeline.train import train_models
from pipeline.evaluate import evaluate, plot_feature_importance, plot_actual_vs_predicted


def run_pipeline(csv_path: str = "data/raw/housing.csv") -> dict:
    """
    Full training pipeline: load → preprocess → train → evaluate → save plots.
    Returns metrics dict.
    """
    print("\n=== House Price Prediction — V2 Training Pipeline ===\n")

    print("[1/4] Loading data...")
    df = load_data(csv_path)

    print("[2/4] Preprocessing...")
    data = preprocess(df)

    print("[3/4] Training models (primary + quantile bounds)...")
    models = train_models(data)

    print("[4/4] Evaluating...")
    metrics = evaluate(models["primary"], data)
    plot_feature_importance(models["primary"], data["feature_names"])
    plot_actual_vs_predicted(models["primary"], data)

    print("\n=== Pipeline Complete ===")
    print(f"  Test RMSE : {metrics['test_rmse']}")
    print(f"  Test R²   : {metrics['test_r2']}")
    return metrics
```

---

### STEP 8 — `tuning/tune.py`

**Responsibility:** Run Optuna hyperparameter search for XGBoost. Saves best params to `models/best_params.json`.

**Run this once before the final training run to get optimal parameters.**

```python
# tuning/tune.py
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
```

---

### STEP 9 — `explainability/shap_explainer.py`

**Responsibility:** Wrap SHAP's TreeExplainer to generate per-prediction feature contributions.

```python
# explainability/shap_explainer.py
import shap
import numpy as np
from typing import Optional

_explainer_cache: Optional[shap.TreeExplainer] = None


def get_explainer(model) -> shap.TreeExplainer:
    """Return a cached TreeExplainer for the given model."""
    global _explainer_cache
    if _explainer_cache is None:
        _explainer_cache = shap.TreeExplainer(model)
    return _explainer_cache


def explain_prediction(
    model,
    X: np.ndarray,
    feature_names: list[str],
    top_n: int = 10,
) -> list[dict]:
    """
    Compute SHAP values for a single prediction (X must be shape (1, n_features)).

    Returns list of dicts sorted by |shap_value| descending:
        [{"feature": str, "value": float, "shap_value": float}, ...]
    """
    explainer = get_explainer(model)
    shap_values = explainer.shap_values(X)

    # shap_values shape: (1, n_features)
    sv = shap_values[0] if shap_values.ndim > 1 else shap_values
    raw_values = X[0]

    contributions = [
        {
            "feature": feature_names[i],
            "value": round(float(raw_values[i]), 4),
            "shap_value": round(float(sv[i]), 4),
        }
        for i in range(len(feature_names))
    ]

    # Sort by absolute SHAP value — most influential first
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return contributions[:top_n]
```

---

### STEP 10 — `api/schemas.py`

**Responsibility:** Define Pydantic input/output models. All API validation runs through these.

```python
# api/schemas.py
from pydantic import BaseModel, Field
from typing import Optional


class PropertyInput(BaseModel):
    """Raw property features as entered by the user. All fields optional — missing values use training medians."""

    GrLivArea: Optional[float] = Field(None, description="Above-grade living area (sq ft)", ge=0)
    TotalBsmtSF: Optional[float] = Field(None, description="Total basement area (sq ft)", ge=0)
    FirstFlrSF: Optional[float] = Field(None, alias="1stFlrSF", description="First floor sq ft", ge=0)
    SecondFlrSF: Optional[float] = Field(None, alias="2ndFlrSF", description="Second floor sq ft", ge=0)
    OverallQual: Optional[int] = Field(None, description="Overall quality (1–10)", ge=1, le=10)
    OverallCond: Optional[int] = Field(None, description="Overall condition (1–10)", ge=1, le=10)
    YearBuilt: Optional[int] = Field(None, description="Year built", ge=1800, le=2030)
    YearRemodAdd: Optional[int] = Field(None, description="Year remodelled", ge=1800, le=2030)
    YrSold: Optional[int] = Field(None, description="Year sold", ge=1990, le=2030)
    GarageArea: Optional[float] = Field(None, description="Garage area (sq ft)", ge=0)
    FullBath: Optional[int] = Field(None, description="Full bathrooms above grade", ge=0)
    HalfBath: Optional[int] = Field(None, description="Half bathrooms above grade", ge=0)
    Neighborhood: Optional[str] = Field(None, description="Neighborhood")
    BldgType: Optional[str] = Field(None, description="Building type")
    HouseStyle: Optional[str] = Field(None, description="House style")
    ExterQual: Optional[str] = Field(None, description="Exterior quality (Ex/Gd/TA/Fa/Po)")
    KitchenQual: Optional[str] = Field(None, description="Kitchen quality (Ex/Gd/TA/Fa/Po)")

    model_config = {"populate_by_name": True}


class SHAPContribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Point estimate in dollars")
    price_lower: float = Field(..., description="10th percentile estimate in dollars")
    price_upper: float = Field(..., description="90th percentile estimate in dollars")
    confidence_interval: str = Field(..., description="Human-readable interval string")
    shap_contributions: list[SHAPContribution] = Field(..., description="Top 10 SHAP features")
    extrapolation_warning: Optional[str] = Field(None, description="Warning if input is outside training range")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "2.0"
```

---

### STEP 11 — `api/routes/health.py`

```python
# api/routes/health.py
import os
from fastapi import APIRouter
from api.schemas import HealthResponse

router = APIRouter()
MODEL_PATH = "models/house_price_model.pkl"


@router.get("/api/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=os.path.exists(MODEL_PATH),
    )
```

---

### STEP 12 — `api/routes/predict.py`

**Responsibility:** Handle `POST /api/predict`. This is the core API endpoint.

```python
# api/routes/predict.py
import numpy as np
from fastapi import APIRouter, HTTPException
from api.schemas import PropertyInput, PredictionResponse, SHAPContribution
from pipeline.train import load_model_bundle
from pipeline.preprocess import build_inference_input
from explainability.shap_explainer import explain_prediction

router = APIRouter()

# Module-level model bundle — loaded once on first request, cached for all subsequent requests
_bundle = None


def get_bundle() -> dict:
    global _bundle
    if _bundle is None:
        try:
            _bundle = load_model_bundle()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return _bundle


@router.post("/api/predict", response_model=PredictionResponse)
def predict(body: PropertyInput):
    """
    Predict sale price for a property.

    Returns:
    - Point estimate (primary XGBoost)
    - Confidence interval (10th–90th percentile quantile models)
    - SHAP feature contributions (top 10)
    - Extrapolation warning if input is out of training range
    """
    bundle = get_bundle()
    model = bundle["model"]
    lower_model = bundle["lower"]
    upper_model = bundle["upper"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]

    # Serialize pydantic model → dict, handling aliases (1stFlrSF, 2ndFlrSF)
    raw_input = body.model_dump(by_alias=True, exclude_none=True)

    # Build scaled input array
    X = build_inference_input(raw_input, feature_names, scaler)

    # Point estimate
    log_price = float(model.predict(X)[0])
    predicted_price = float(np.expm1(log_price))

    # Confidence interval from quantile models
    log_lower = float(lower_model.predict(X)[0])
    log_upper = float(upper_model.predict(X)[0])
    price_lower = float(np.expm1(log_lower))
    price_upper = float(np.expm1(log_upper))

    # Ensure lower <= point <= upper (quantile crossing is rare but possible)
    price_lower = min(price_lower, predicted_price)
    price_upper = max(price_upper, predicted_price)

    confidence_interval = (
        f"${price_lower:,.0f} – ${price_upper:,.0f}"
    )

    # SHAP explanation
    shap_raw = explain_prediction(model, X, feature_names, top_n=10)
    shap_contributions = [
        SHAPContribution(**item) for item in shap_raw
    ]

    # Extrapolation check: flag if GrLivArea or OverallQual is extreme
    warning = None
    if body.GrLivArea and body.GrLivArea > 5000:
        warning = "GrLivArea exceeds typical training range (>5000 sqft). Prediction may be less reliable."
    if body.GrLivArea and body.GrLivArea < 300:
        warning = "GrLivArea is very small (<300 sqft). Prediction may be less reliable."

    return PredictionResponse(
        predicted_price=round(predicted_price, 2),
        price_lower=round(price_lower, 2),
        price_upper=round(price_upper, 2),
        confidence_interval=confidence_interval,
        shap_contributions=shap_contributions,
        extrapolation_warning=warning,
    )
```

---

### STEP 13 — `api/main.py`

**Responsibility:** Wire up the FastAPI app, mount routes, serve the frontend static file.

```python
# api/main.py
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from api.routes import health, predict
import os

app = FastAPI(
    title="House Price Prediction API",
    description="XGBoost-powered property valuation with SHAP explainability",
    version="2.0",
)

# Register API routes
app.include_router(health.router)
app.include_router(predict.router)

# Serve the frontend index.html at root
@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse("frontend/index.html")
```

---

### STEP 14 — `frontend/index.html`

**Responsibility:** Single-page HTML form. Fetches `POST /api/predict` and renders the response inline. No build step, no framework, no npm.

Build this file with exactly the following features:
- Input form for all PropertyInput fields (numeric sliders/inputs + dropdowns for categoricals)
- Submit button that calls `POST /api/predict` via `fetch()`
- Results panel showing:
  - Predicted price (large, prominent)
  - Confidence interval (10th–90th percentile)
  - Horizontal bar chart of SHAP contributions (rendered with vanilla JS `<canvas>` or inline SVG — do **not** use any CDN library)
  - Extrapolation warning shown if present
- Loading state while the request is in flight
- Error state if the API returns an error
- Clean, professional styling — use CSS only (no Tailwind CDN, no Bootstrap CDN)
- No external resources of any kind — fully offline after install

**Minimum form fields to include:**

| Field | Input Type | Default Value |
|---|---|---|
| GrLivArea | number (range 300–6000) | 1500 |
| OverallQual | range slider (1–10) | 5 |
| YearBuilt | number (1900–2024) | 1990 |
| TotalBsmtSF | number (0–3000) | 800 |
| GarageArea | number (0–1500) | 400 |
| FullBath | number (0–5) | 2 |
| HalfBath | number (0–3) | 0 |
| ExterQual | select: Ex / Gd / TA / Fa / Po | TA |
| KitchenQual | select: Ex / Gd / TA / Fa / Po | TA |

**JavaScript contract — the fetch call must look exactly like this:**

```javascript
const response = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
        GrLivArea: parseFloat(form.GrLivArea.value),
        OverallQual: parseInt(form.OverallQual.value),
        YearBuilt: parseInt(form.YearBuilt.value),
        TotalBsmtSF: parseFloat(form.TotalBsmtSF.value),
        GarageArea: parseFloat(form.GarageArea.value),
        FullBath: parseInt(form.FullBath.value),
        HalfBath: parseInt(form.HalfBath.value),
        ExterQual: form.ExterQual.value,
        KitchenQual: form.KitchenQual.value,
    })
});
const data = await response.json();
// data.predicted_price → dollar amount
// data.confidence_interval → string e.g. "$180,000 – $230,000"
// data.shap_contributions → array of {feature, value, shap_value}
// data.extrapolation_warning → string | null
```

**SHAP bar chart rendering:**
- Render inside a `<canvas>` element
- Bar width proportional to absolute `shap_value`
- Positive SHAP values: green bars (price up)
- Negative SHAP values: red bars (price down)
- Feature name labels on the left
- Numeric shap_value on the right of each bar

---

### STEP 15 — `run_training.py`

```python
# run_training.py
"""
CLI entry point for V2 training.

Usage:
    python run_training.py              # train only
    python run_training.py --tune       # run Optuna first, then train
    python run_training.py --tune --trials 100
"""
import argparse
from pipeline.runner import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="House Price V2 Training")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning before training")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials (default: 50)")
    parser.add_argument("--csv", type=str, default="data/raw/housing.csv", help="Path to housing CSV")
    args = parser.parse_args()

    if args.tune:
        from tuning.tune import run_tuning
        print("Running hyperparameter tuning first...")
        run_tuning(n_trials=args.trials, csv_path=args.csv)

    run_pipeline(csv_path=args.csv)


if __name__ == "__main__":
    main()
```

---

### STEP 16 — `run_server.py`

```python
# run_server.py
"""
CLI entry point to start the FastAPI development server.

Usage:
    python run_server.py

Server runs at: http://localhost:8000
API docs at:    http://localhost:8000/docs
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,           # auto-reload on code changes
        log_level="info",
    )
```

---

## 6. API Contract

### `GET /api/health`

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "2.0"
}
```

---

### `POST /api/predict`

**Request body (all fields optional — missing values use training medians):**
```json
{
  "GrLivArea": 1800,
  "OverallQual": 7,
  "YearBuilt": 2003,
  "TotalBsmtSF": 900,
  "GarageArea": 480,
  "FullBath": 2,
  "HalfBath": 1,
  "ExterQual": "Gd",
  "KitchenQual": "Gd"
}
```

**Response:**
```json
{
  "predicted_price": 212400.00,
  "price_lower": 184300.00,
  "price_upper": 245800.00,
  "confidence_interval": "$184,300 – $245,800",
  "shap_contributions": [
    {"feature": "OverallQual", "value": 7.0, "shap_value": 0.1823},
    {"feature": "GrLivArea",   "value": 1800.0, "shap_value": 0.1204},
    {"feature": "TotalSF",     "value": 2700.0, "shap_value": 0.0981}
  ],
  "extrapolation_warning": null
}
```

**Error response (model not trained):**
```json
{"detail": "Model not found at models/house_price_model.pkl. Run: python run_training.py"}
```

---

## 7. Tests

### `tests/test_pipeline.py`

```python
# tests/test_pipeline.py
import numpy as np
import pytest
from pipeline.ingest import load_data
from pipeline.features import engineer_features
from pipeline.preprocess import preprocess

@pytest.fixture(scope="module")
def data():
    return preprocess(load_data())

def test_load_data():
    df = load_data()
    assert df.shape[0] > 100
    assert "SalePrice" in df.columns

def test_feature_engineering_adds_columns():
    df = load_data()
    df_feat = engineer_features(df)
    for col in ["TotalSF", "HouseAge", "RemodelAge", "TotalBaths"]:
        assert col in df_feat.columns

def test_feature_engineering_no_mutation():
    df = load_data()
    original_cols = list(df.columns)
    engineer_features(df)
    assert list(df.columns) == original_cols

def test_no_data_leakage_in_scaler(data):
    """Test set mean must NOT be ~0 — if it is, scaler was refit on test data."""
    test_mean = np.abs(data["X_test"].mean(axis=0)).mean()
    assert test_mean > 0.01, "Possible data leakage: X_test mean is ~0"

def test_train_test_split_sizes(data):
    total = data["X_train"].shape[0] + data["X_test"].shape[0]
    assert data["X_train"].shape[0] > data["X_test"].shape[0]
    assert data["X_train"].shape[1] == data["X_test"].shape[1]

def test_target_is_log_transformed(data):
    """y values should be in log scale — all < 20 (log(SalePrice) is ~11–13)."""
    assert data["y_train"].max() < 20
    assert data["y_train"].min() > 0
```

### `tests/test_api.py`

```python
# tests/test_api.py
# Requires: models must be trained first (run python run_training.py)
import pytest
from fastapi.testclient import TestClient

@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)

def test_health_endpoint(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_returns_200(client):
    payload = {
        "GrLivArea": 1500,
        "OverallQual": 6,
        "YearBuilt": 2000,
        "TotalBsmtSF": 800,
        "GarageArea": 400,
        "FullBath": 2,
        "HalfBath": 0,
        "ExterQual": "TA",
        "KitchenQual": "TA"
    }
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["predicted_price"] > 10_000
    assert data["price_lower"] <= data["predicted_price"]
    assert data["price_upper"] >= data["predicted_price"]
    assert len(data["shap_contributions"]) > 0

def test_predict_empty_body(client):
    """Empty body should still return a prediction using training medians."""
    r = client.post("/api/predict", json={})
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 0

def test_predict_tiny_house(client):
    r = client.post("/api/predict", json={"GrLivArea": 300, "OverallQual": 1})
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 0

def test_predict_luxury_house(client):
    r = client.post("/api/predict", json={"GrLivArea": 5500, "OverallQual": 10})
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 100_000
    assert r.json()["extrapolation_warning"] is not None

def test_confidence_interval_ordering(client):
    r = client.post("/api/predict", json={"GrLivArea": 2000, "OverallQual": 7})
    data = r.json()
    assert data["price_lower"] <= data["predicted_price"] <= data["price_upper"]
```

### `tests/test_shap.py`

```python
# tests/test_shap.py
import numpy as np
import pytest

def test_shap_returns_correct_structure():
    from pipeline.train import load_model_bundle
    from pipeline.ingest import load_data
    from pipeline.preprocess import preprocess, build_inference_input
    from explainability.shap_explainer import explain_prediction

    bundle = load_model_bundle()
    data = preprocess(load_data())
    X = data["X_test"][:1]
    contributions = explain_prediction(bundle["model"], X, data["feature_names"], top_n=10)

    assert len(contributions) == 10
    for item in contributions:
        assert "feature" in item
        assert "shap_value" in item
        assert isinstance(item["shap_value"], float)

def test_shap_sorted_by_importance():
    from pipeline.train import load_model_bundle
    from pipeline.ingest import load_data
    from pipeline.preprocess import preprocess
    from explainability.shap_explainer import explain_prediction

    bundle = load_model_bundle()
    data = preprocess(load_data())
    X = data["X_test"][:1]
    contributions = explain_prediction(bundle["model"], X, data["feature_names"])

    abs_values = [abs(c["shap_value"]) for c in contributions]
    assert abs_values == sorted(abs_values, reverse=True)
```

---

## 8. Execution Sequence

Run these commands in exact order. Never skip a step.

```bash
# ── 0. Setup ──────────────────────────────────────────────────────────────────
git clone <repo-url> house-price-v2
cd house-price-v2
python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt

# ── 1. Place dataset ──────────────────────────────────────────────────────────
mkdir -p data/raw
cp /path/to/housing.csv data/raw/housing.csv

# ── 2. Verify dependencies ────────────────────────────────────────────────────
python -c "import fastapi, xgboost, shap, optuna; print('✓ All deps OK')"

# ── 3. Run pipeline tests (before training) ───────────────────────────────────
pytest tests/test_pipeline.py -v

# ── 4a. (Optional but recommended) Run Optuna tuning ─────────────────────────
python run_training.py --tune --trials 50
# Expected runtime: ~5–10 minutes
# Saves best params to: models/best_params.json

# ── 4b. Train models (with or without tuning) ─────────────────────────────────
python run_training.py
# Expected: RMSE < 0.13, R² > 0.87
# Saves:
#   models/house_price_model.pkl
#   models/house_price_lower.pkl
#   models/house_price_upper.pkl
#   outputs/feature_importance.png
#   outputs/actual_vs_predicted.png

# ── 5. Run API + SHAP tests ───────────────────────────────────────────────────
pytest tests/ -v

# ── 6. Start the server ───────────────────────────────────────────────────────
python run_server.py

# ── 7. Open in browser ────────────────────────────────────────────────────────
# UI:      http://localhost:8000
# API:     http://localhost:8000/api/predict
# Docs:    http://localhost:8000/docs
# Health:  http://localhost:8000/api/health
```

---

## 9. V2 Success Metrics

All must pass before V2 is considered complete.

| Metric | Target | How to Verify |
|---|---|---|
| **Test RMSE** | < 0.13 | Printed after `run_training.py` |
| **Test R²** | > 0.87 | Printed after `run_training.py` |
| **API response time** | < 500ms per request | FastAPI logs in terminal |
| **SHAP contributions count** | 10 per response | Check response JSON |
| **Confidence interval ordering** | lower ≤ point ≤ upper | `test_api.py` assertion |
| **All tests pass** | 100% | `pytest tests/ -v` |
| **UI loads in browser** | No JS errors | Browser console |
| **Empty body returns valid prediction** | Yes | `test_api.py::test_predict_empty_body` |
| **Auto-docs available** | Yes | `http://localhost:8000/docs` renders |

---

## 10. Risk Areas — Do Not Skip These

| Risk | Where | Mitigation |
|---|---|---|
| **Quantile model crossing** | `predict.py` | Always enforce `price_lower ≤ predicted ≤ price_upper` after `np.expm1` |
| **SHAP memory spike** | `shap_explainer.py` | Use `TreeExplainer` (not `KernelExplainer`) — XGBoost-native, fast |
| **Feature column mismatch at inference** | `preprocess.py::build_inference_input` | Always `reindex(columns=feature_names, fill_value=0)` |
| **Model not loaded error (503)** | `predict.py` | Raise `HTTPException(503)` with clear message pointing to `run_training.py` |
| **Log transform not reversed** | `predict.py` | Every `model.predict()` call must be followed by `np.expm1()` |
| **Data leakage via scaler** | `preprocess.py` | `scaler.fit_transform(X_train)` only — `scaler.transform(X_test)` always |
| **CORS if testing from different port** | `api/main.py` | Add `CORSMiddleware` if the frontend is served from a different port than 8000 |

**CORS middleware (add to `api/main.py` if needed):**
```python
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
```

---

## 11. What Is Explicitly Out of Scope for V2

Do not implement any of the following — they belong to V3 or later:

- Docker or Docker Compose
- PostgreSQL, SQLite, or any database
- User authentication or API keys
- Deployment to any cloud provider
- Automated model retraining
- MLflow or any experiment tracking service
- CI/CD pipelines
- Real-time data from Zillow, MLS, or any external API
- Multi-user support

---

## 12. README_V2.md — Required Sections

Write a `README_V2.md` file that covers exactly:

1. **What V2 adds** over V1 (API, UI, SHAP, confidence intervals, tuning)
2. **V1 results** (copy from this document: XGBoost RMSE 0.12853, R² 0.8689)
3. **Setup instructions** — exact commands from Section 8
4. **API reference** — copy the contract from Section 6
5. **How the confidence interval works** — quantile regression at q=0.10 and q=0.90
6. **How SHAP works** — one paragraph: TreeExplainer, what positive/negative means
7. **Project structure** diagram — copy from Section 2

---

*End of V2 Agent Handover Document*
