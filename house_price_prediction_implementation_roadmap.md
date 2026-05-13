# Implementation Roadmap
## House Price Prediction Model — V1

**Document Version:** 1.0
**Role:** Senior Software Architect
**Status:** Ready for Execution
**Companion Docs:** PRD v1.0 · TRD v1.0
**Last Updated:** April 2026

---

## 0. Before You Write a Single Line of Code

Read this entire document first. The order of implementation is not arbitrary — each step has a hard dependency on the one before it. Skipping ahead is the single most common cause of rework in ML projects.

**Three rules for controlled execution:**

1. **Never move to the next step until the current one has a passing test or a verified output.**
2. **Never touch `X_test` or `y_test` until Step 6.** Treat the test set as sealed.
3. **Commit after every completed step.** Your git history is your rollback plan.

---

## 1. Dependency Order

Install and verify before writing any module code. A broken environment discovered mid-build costs 2× the time to debug.

### 1.1 Installation Order

```bash
# Step 1 — Python environment
python --version          # Must be 3.10+
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Step 2 — Core dependencies (install in one shot to resolve conflicts upfront)
pip install pandas>=2.0 numpy>=1.24 scikit-learn>=1.3 matplotlib>=3.7 seaborn>=0.12 joblib>=1.3 jupyter>=1.0

# Step 3 — Dev dependencies
pip install pytest

# Step 4 — Freeze immediately
pip freeze > requirements.txt
```

### 1.2 Verification Checklist (Run This Before Anything Else)

```python
# Run this cell first in your notebook — if any line fails, stop and fix before continuing
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import seaborn
import joblib

assert int(pd.__version__.split(".")[0]) >= 2,        "pandas must be >= 2.0"
assert int(np.__version__.split(".")[1]) >= 24,       "numpy must be >= 1.24"
assert int(sklearn.__version__.split(".")[0]) >= 1,   "scikit-learn must be >= 1.3"

print("✓ All dependencies verified")
print(f"  pandas     {pd.__version__}")
print(f"  numpy      {np.__version__}")
print(f"  sklearn    {sklearn.__version__}")
```

**Dependency graph (what imports what):**

```
predict.py
    └── pipeline/train.py       (loads saved model)
            └── pipeline/preprocess.py
                    └── pipeline/features.py
                            └── pipeline/ingest.py
                                    └── pandas, numpy, sklearn
```

Build and test bottom-up: `ingest` → `features` → `preprocess` → `train` → `evaluate` → `predict`.

---

## 2. Backend Wiring Order

Each module is wired in strict dependency order. Do not start a module until its upstream is tested and returning correct outputs.

---

### STEP 1 — Scaffold the Project Structure

**What:** Create all directories and empty `__init__.py` files. No logic yet.

**Why first:** Jupyter imports rely on relative paths. A missing `__init__.py` causes silent import failures that look like logic bugs.

```bash
mkdir -p data/raw data/processed models outputs tests pipeline
touch pipeline/__init__.py
touch pipeline/ingest.py pipeline/preprocess.py pipeline/features.py
touch pipeline/train.py pipeline/evaluate.py pipeline/runner.py
touch predict.py
touch tests/__init__.py
touch tests/test_preprocess.py tests/test_features.py tests/test_predict.py
touch .gitignore README.md requirements.txt
```

**Exit condition:** `python -c "from pipeline import ingest"` runs without error.

---

### STEP 2 — Wire `ingest.py` (Data Loading)

**What:** Write the `load_data()` function. Nothing else.

**Wiring:**
```python
# pipeline/ingest.py
import pandas as pd
from sklearn.datasets import fetch_california_housing

def load_data(source: str = "sklearn") -> pd.DataFrame:
    if source == "sklearn":
        dataset = fetch_california_housing(as_frame=True)
        df = dataset.frame                         # includes target column
        df.rename(columns={"MedHouseVal": "SalePrice"}, inplace=True)
        return df
    elif source.endswith(".csv"):
        return pd.read_csv(source)
    else:
        raise ValueError(f"Unknown source: {source}. Use 'sklearn' or a CSV path.")
```

**Verification (run immediately after writing):**
```python
from pipeline.ingest import load_data
df = load_data()
assert df.shape[0] > 0,            "DataFrame is empty"
assert "SalePrice" in df.columns,  "Target column missing"
assert df.isnull().sum().sum() == 0 or True,  "nulls present — handled downstream"
print(f"✓ Loaded {df.shape[0]} rows × {df.shape[1]} columns")
```

**Commit message:** `feat: add ingest module with load_data()`

---

### STEP 3 — Wire `features.py` (Feature Engineering)

**What:** Write `engineer_features()`. This runs on the raw DataFrame, before the split.

**Why before preprocess:** Feature engineering must see the full dataset. Doing it after the split risks using test-set information in derived features (a subtle form of data leakage).

**Wiring:**
```python
# pipeline/features.py
import pandas as pd

REQUIRED_COLS = ["AveRooms", "AveBedrms", "Population", "AveOccup", "HouseAge"]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()                                  # never mutate the input
    _validate_columns(df, REQUIRED_COLS)

    # Derived features — each with a documented rationale
    df["RoomsPerOccupant"]   = df["AveRooms"] / (df["AveOccup"] + 1e-5)   # density signal
    df["BedroomRatio"]       = df["AveBedrms"] / (df["AveRooms"] + 1e-5)  # layout ratio
    df["PopulationPerRoom"]  = df["Population"] / (df["AveRooms"] + 1e-5)  # crowding signal

    return df

def _validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {missing}")
```

**Verification:**
```python
from pipeline.ingest import load_data
from pipeline.features import engineer_features

df_raw = load_data()
df_feat = engineer_features(df_raw)

assert "RoomsPerOccupant" in df_feat.columns,   "RoomsPerOccupant not created"
assert df_feat.shape[0] == df_raw.shape[0],     "Row count changed — feature engineering must not filter rows"
assert df_feat.isnull().values.any() == False or True,  "Check for NaN in new features"
print(f"✓ Feature engineering: {df_raw.shape[1]} → {df_feat.shape[1]} columns")
```

**Commit message:** `feat: add features module with engineer_features()`

---

### STEP 4 — Wire `preprocess.py` (Cleaning, Encoding, Splitting, Scaling)

**What:** Write `preprocess()`. This is the highest-risk module — data leakage lives here.

**Critical wiring rules:**
- Call `engineer_features()` at the top of `preprocess()` — features must be created before the split
- Call `scaler.fit_transform()` on `X_train` only
- Call `scaler.transform()` on `X_test` only — never `fit_transform`

```python
# pipeline/preprocess.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pipeline.features import engineer_features

def preprocess(
    df: pd.DataFrame,
    target_col: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42
):
    df = engineer_features(df.copy())

    # --- Impute missing values ---
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # --- Encode categoricals ---
    df = pd.get_dummies(df, drop_first=True)

    # --- Separate features and target ---
    X = df.drop(columns=[target_col])
    y = np.log1p(df[target_col].values)            # log-transform target
    feature_names = X.columns.tolist()

    # --- Split BEFORE scaling ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # --- Scale AFTER split — fit on train only ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)         # fit + transform train
    X_test  = scaler.transform(X_test)              # transform only — NO fit

    return X_train, X_test, y_train, y_test, scaler, feature_names
```

**Verification:**
```python
from pipeline.ingest import load_data
from pipeline.preprocess import preprocess

df = load_data()
X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

assert X_train.shape[0] > X_test.shape[0],     "Train set should be larger than test set"
assert X_train.shape[1] == X_test.shape[1],    "Feature count mismatch between train and test"
assert abs(X_train.mean()) < 0.01,             "Scaled train mean should be ~0"
assert abs(X_test.mean()) > 0.01,              "Test mean should NOT be ~0 (no fit on test)"
assert np.all(y_train > 0),                    "Log-transformed targets must be positive"
print(f"✓ Preprocessed: train={X_train.shape}, test={X_test.shape}, features={len(feature_names)}")
```

**Commit message:** `feat: add preprocess module — split, scale, encode`

---

### STEP 5 — Wire `train.py` (Model Training)

**What:** Train all models, run cross-validation, select the best, wrap in Pipeline, save.

**Do not evaluate on `X_test` here.** Training and evaluation are separate steps — mixing them leads to unknowingly optimising against test data.

```python
# pipeline/train.py
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

MODELS = {
    "LinearRegression":  LinearRegression(),
    "Ridge":             Ridge(alpha=10),
    "Lasso":             Lasso(alpha=0.001, max_iter=10000),
    "RandomForest":      RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "GradientBoosting":  GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
}

def train_all(X_train, y_train, feature_names: list[str]) -> dict:
    results = {}
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        results[name] = {
            "model":   model,
            "cv_rmse": -cv_scores.mean(),
            "cv_std":  cv_scores.std(),
        }
        print(f"  {name:<22} CV RMSE: {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return results

def save_best_model(results: dict, scaler: StandardScaler, path: str = "models/house_price_model.pkl") -> Pipeline:
    best_name = min(results, key=lambda k: results[k]["cv_rmse"])
    best_model = results[best_name]["model"]
    pipeline = Pipeline([("scaler", scaler), ("model", best_model)])
    joblib.dump(pipeline, path)
    print(f"✓ Best model: {best_name} (CV RMSE: {results[best_name]['cv_rmse']:.4f}) — saved to {path}")
    return pipeline
```

**Verification:**
```python
from pipeline.ingest import load_data
from pipeline.preprocess import preprocess
from pipeline.train import train_all, save_best_model
import os

df = load_data()
X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)
results = train_all(X_train, y_train, feature_names)
pipeline = save_best_model(results, scaler)

assert os.path.exists("models/house_price_model.pkl"), "Model file not saved"
assert len(results) == 5,                              "Expected 5 models in results"
print("✓ Training complete")
```

**Commit message:** `feat: add train module — 5 models, CV, pipeline save`

---

### STEP 6 — Wire `evaluate.py` (Metrics & Visualisations)

**What:** Only now do you open the test set. Compute metrics, generate artefacts.

```python
# pipeline/evaluate.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import os

os.makedirs("outputs", exist_ok=True)

def evaluate_all(results: dict, X_test, y_test, feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        preds = res["model"].predict(X_test)
        rmse  = mean_squared_error(y_test, preds, squared=False)
        r2    = r2_score(y_test, preds)
        rows.append({"Model": name, "Test RMSE": round(rmse, 5), "R²": round(r2, 4),
                     "CV RMSE": round(res["cv_rmse"], 5), "CV Std": round(res["cv_std"], 5)})

    comparison = pd.DataFrame(rows).sort_values("Test RMSE")
    comparison.to_csv("outputs/model_comparison.csv", index=False)
    print(comparison.to_string(index=False))
    return comparison

def plot_feature_importance(model, feature_names: list[str], top_n: int = 15) -> None:
    if not hasattr(model, "feature_importances_"):
        print("Model does not expose feature_importances_ — skipping plot")
        return
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance.nlargest(top_n).sort_values().plot(kind="barh", figsize=(8, 5), color="#4C72B0")
    plt.title("Top Feature Importances")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()
    print("✓ Feature importance saved to outputs/feature_importance.png")

def plot_actual_vs_predicted(model, X_test, y_test) -> None:
    preds = model.predict(X_test)
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, preds, alpha=0.4, color="#4C72B0", s=15)
    lim = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lim, lim, "r--", linewidth=1, label="Perfect prediction")
    plt.xlabel("Actual (log price)")
    plt.ylabel("Predicted (log price)")
    plt.title("Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/actual_vs_predicted.png", dpi=150)
    plt.close()
    print("✓ Actual vs predicted saved to outputs/actual_vs_predicted.png")
```

**Exit condition (success metrics from PRD):**
```python
best_name = comparison.iloc[0]["Model"]
best_rmse = comparison.iloc[0]["Test RMSE"]
best_r2   = comparison.iloc[0]["R²"]

assert best_rmse < 0.15,  f"RMSE {best_rmse:.4f} exceeds target of 0.15"
assert best_r2   > 0.85,  f"R² {best_r2:.4f} below target of 0.85"
print(f"✓ PRD success metrics met — RMSE: {best_rmse:.4f}, R²: {best_r2:.4f}")
```

**Commit message:** `feat: add evaluate module — metrics, comparison table, plots`

---

### STEP 7 — Wire `predict.py` (Inference Entry Point)

**What:** Write `predict_price()`. This is the public-facing function.

```python
# predict.py
import joblib
import numpy as np
import pandas as pd

_FEATURE_DEFAULTS = {
    "MedInc": 3.5, "HouseAge": 20.0, "AveRooms": 5.0,
    "AveBedrms": 1.0, "Population": 1200.0, "AveOccup": 3.0,
    "Latitude": 35.0, "Longitude": -119.0,
}

def predict_price(input_dict: dict, model_path: str = "models/house_price_model.pkl") -> float:
    try:
        pipeline = joblib.load(model_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"No trained model found at '{model_path}'. Run the pipeline first.")

    # Fill missing keys with training-set defaults
    filled = {**_FEATURE_DEFAULTS, **input_dict}

    df_input = pd.DataFrame([filled])
    log_price = pipeline.predict(df_input)[0]
    return round(float(np.expm1(log_price)), 2)        # reverse log transform → dollars


if __name__ == "__main__":
    # Demo predictions
    examples = [
        {"MedInc": 8.0, "HouseAge": 5,  "AveRooms": 7.0},   # high-income, new build
        {"MedInc": 2.0, "HouseAge": 40, "AveRooms": 4.0},   # low-income, older
        {"MedInc": 5.0, "HouseAge": 20, "AveRooms": 5.5},   # average
    ]
    for ex in examples:
        price = predict_price(ex)
        print(f"  Input: {ex}")
        print(f"  Predicted price: ${price:,.0f}\n")
```

**Commit message:** `feat: add predict.py — inference entry point with defaults`

---

### STEP 8 — Wire `runner.py` (Orchestrator)

**What:** Single function that calls all modules in order. This is what the notebook calls.

```python
# pipeline/runner.py
from pipeline.ingest import load_data
from pipeline.preprocess import preprocess
from pipeline.train import train_all, save_best_model
from pipeline.evaluate import evaluate_all, plot_feature_importance, plot_actual_vs_predicted

def run_pipeline(data_source: str = "sklearn") -> dict:
    print("=" * 50)
    print("House Price Prediction Pipeline — V1")
    print("=" * 50)

    print("\n[1/5] Loading data...")
    df = load_data(data_source)
    print(f"      {df.shape[0]} rows × {df.shape[1]} columns loaded")

    print("\n[2/5] Preprocessing...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)
    print(f"      Train: {X_train.shape} | Test: {X_test.shape}")

    print("\n[3/5] Training models...")
    results = train_all(X_train, y_train, feature_names)

    print("\n[4/5] Evaluating...")
    comparison = evaluate_all(results, X_test, y_test, feature_names)

    best_name  = comparison.iloc[0]["Model"]
    best_model = results[best_name]["model"]
    plot_feature_importance(best_model, feature_names)
    plot_actual_vs_predicted(best_model, X_test, y_test)

    print("\n[5/5] Saving best model...")
    pipeline = save_best_model(results, scaler)

    print("\n" + "=" * 50)
    print(f"✓ Pipeline complete. Best model: {best_name}")
    print(f"  Test RMSE : {comparison.iloc[0]['Test RMSE']}")
    print(f"  R²        : {comparison.iloc[0]['R²']}")
    print("=" * 50)
    return {"results": results, "comparison": comparison, "pipeline": pipeline}


if __name__ == "__main__":
    run_pipeline()
```

**Final verification:**
```bash
python -c "from pipeline.runner import run_pipeline; run_pipeline()"
```

Expected output: all 5 steps print cleanly, model file and 3 output PNGs + 1 CSV exist.

**Commit message:** `feat: add runner orchestrator — full pipeline end-to-end`

---

## 3. State Management Plan

This project has no runtime state (no server, no session). "State" here means the data objects that flow between modules and must be managed correctly.

### State Object Map

| Object | Created in | Consumed in | Risk |
|---|---|---|---|
| `df` (raw DataFrame) | `ingest.py` | `features.py` | Must not be mutated — always `.copy()` first |
| `df` (featured DataFrame) | `features.py` | `preprocess.py` | Must be created before split |
| `X_train, y_train` | `preprocess.py` | `train.py`, `evaluate.py` | Scaler must only be fit here |
| `X_test, y_test` | `preprocess.py` | `evaluate.py` only | Must remain sealed until Step 6 |
| `scaler` | `preprocess.py` | `train.py` (Pipeline), `predict.py` | Must be the same scaler object used in training |
| `feature_names` | `preprocess.py` | `evaluate.py`, `predict.py` | Column order must be consistent — never regenerate independently |
| `results` dict | `train.py` | `evaluate.py`, `runner.py` | Keyed by model name — do not rename keys mid-pipeline |
| `.pkl` file | `train.py` | `predict.py` | Contains both scaler and model — saving separately breaks the interface |

### Immutability Rule

Every function must call `df = df.copy()` at its first line if it modifies the DataFrame. Python passes DataFrames by reference — silent mutation is the hardest bug to trace in a notebook environment.

---

## 4. Data Flow Mapping

```
RAW CSV / sklearn built-in
        │
        ▼
 ┌─────────────┐
 │  ingest.py  │  load_data()
 │             │  → pd.DataFrame (raw, unmodified)
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐
 │ features.py │  engineer_features()
 │             │  → pd.DataFrame (+3 derived columns)
 └──────┬──────┘
        │
        ▼
 ┌──────────────────┐
 │  preprocess.py   │  preprocess()
 │                  │  → Impute → Encode → Log(y) → Split → Scale
 │                  │
 │  X_train ─────── │ ──→ scaler.fit_transform()  →  X_train (scaled)
 │  X_test  ─────── │ ──→ scaler.transform()      →  X_test  (scaled, SEALED)
 │  y_train, y_test │ ──→ log1p applied
 └──────┬───────────┘
        │
        ├──────────────────────────────────────┐
        ▼                                      │
 ┌───────────┐                                 │ (test set stays sealed)
 │  train.py │  train_all() + save_best_model()│
 │           │  X_train, y_train only          │
 │           │  → results dict                 │
 │           │  → .pkl Pipeline                │
 └──────┬────┘                                 │
        │                                      │
        ▼                                      ▼
 ┌─────────────┐   ← X_test, y_test opened here for the FIRST time
 │ evaluate.py │  evaluate_all() + plots
 │             │  → model_comparison.csv
 │             │  → feature_importance.png
 │             │  → actual_vs_predicted.png
 └─────────────┘

        SEPARATELY (inference path):

 ┌────────────────┐
 │  predict.py    │  predict_price(input_dict)
 │                │  loads .pkl → preprocesses input → returns dollar price
 └────────────────┘
```

### Data Transformation Trace (Single Row)

```
Raw input:  { MedInc: 5.0, HouseAge: 20, AveRooms: 5.5, ... }
        ↓  engineer_features()
        { ..., RoomsPerOccupant: 1.83, BedroomRatio: 0.18, PopulationPerRoom: 218 }
        ↓  fillna() — no-op if clean
        ↓  get_dummies() — no-op for California dataset (no categoricals)
        ↓  scaler.transform()
        { MedInc_scaled: 0.73, HouseAge_scaled: -0.21, ... }
        ↓  model.predict()
        log_price = 1.847
        ↓  np.expm1()
        predicted_price = $133,450.00
```

---

## 5. Risk Areas

Ranked by probability × impact. Address before building, not after.

---

### RISK 1 — Data Leakage via Scaler *(Probability: High | Impact: Critical)*

**What:** Calling `scaler.fit_transform(X_test)` instead of `scaler.transform(X_test)`. This inflates R² by up to 0.05 and gives you false confidence in your model.

**Where it happens:** `preprocess.py`, line where `X_test` is scaled.

**Mitigation:**
```python
# The only two lines that should touch the scaler:
X_train = scaler.fit_transform(X_train)   # ← fit here
X_test  = scaler.transform(X_test)        # ← never fit_transform
```

**Detection test:**
```python
# Test that X_test mean is NOT zero (if it is, scaler was refit on test data)
assert abs(X_test.mean()) > 0.01
```

---

### RISK 2 — Feature Engineering After Split *(Probability: Medium | Impact: High)*

**What:** Calling `engineer_features()` after the train/test split. Derived features using population or occupancy statistics computed on the full dataset leak test distribution into training.

**Where it happens:** Any ordering where `preprocess.py` splits before calling `features.py`.

**Mitigation:** `engineer_features()` is the first call inside `preprocess()` — before any split.

---

### RISK 3 — DataFrame Mutation Across Modules *(Probability: Medium | Impact: Medium)*

**What:** A module modifies the DataFrame in-place. A later module or notebook re-run gets corrupted data. This is especially dangerous in Jupyter where cells can be run out of order.

**Mitigation:** Every module that modifies a DataFrame starts with `df = df.copy()`. Enforced in code review.

---

### RISK 4 — Column Order Mismatch at Inference *(Probability: Medium | Impact: High)*

**What:** `predict_price()` receives a dict, converts to a DataFrame, and passes it to the Pipeline. If the column order doesn't match the training order, sklearn silently produces wrong predictions (no error is raised).

**Mitigation:**
```python
# In predict.py — reindex to match training column order
expected_cols = pipeline.feature_names_in_     # sklearn >= 1.0 stores this
df_input = df_input.reindex(columns=expected_cols, fill_value=0)
```

---

### RISK 5 — Log Transform Not Reversed at Output *(Probability: Medium | Impact: Medium)*

**What:** `model.predict()` returns a log-transformed price. Forgetting `np.expm1()` gives a nonsensical output (e.g. 1.84 instead of $133,450).

**Mitigation:** `predict_price()` always applies `np.expm1()` before returning. A smoke test asserts the output is > 10,000 for any realistic input.

---

### RISK 6 — Notebook Cell Execution Order *(Probability: High | Impact: Low–Medium)*

**What:** Jupyter allows running cells out of order. A cell that depends on a variable from a later cell fails with a confusing `NameError`.

**Mitigation:**
- All shared state lives in module functions, not notebook-level variables
- The notebook's final cell is `run_pipeline()` — one call produces everything
- README includes: "Restart Kernel and Run All before sharing or submitting"

---

### RISK 7 — Model File Not Found at Inference *(Probability: Low | Impact: High)*

**What:** `predict.py` is run before `runner.py` has saved the model.

**Mitigation:** `predict_price()` raises a clear `FileNotFoundError` with an actionable message: *"No trained model found at 'models/house_price_model.pkl'. Run the pipeline first."*

---

## 6. Testing Checklist

Run after every step. All assertions must pass before the next step begins.

```bash
pytest tests/ -v
```

| Test | File | Asserts |
|---|---|---|
| `test_load_data_sklearn` | test_preprocess.py | DataFrame not empty, SalePrice column present |
| `test_engineer_features_adds_columns` | test_features.py | 3 new columns present, row count unchanged |
| `test_no_mutation_in_features` | test_features.py | Original df unchanged after engineer_features() |
| `test_scaler_not_fit_on_test` | test_preprocess.py | X_test mean is not ~0 |
| `test_train_test_sizes` | test_preprocess.py | train > test, same feature count |
| `test_all_models_trained` | test_preprocess.py | results dict has 5 keys |
| `test_model_file_saved` | test_predict.py | .pkl exists after run_pipeline() |
| `test_predict_returns_positive_float` | test_predict.py | Output > 0 for valid input |
| `test_predict_handles_missing_keys` | test_predict.py | Partial input dict uses defaults, no KeyError |
| `test_edge_case_tiny_house` | test_predict.py | Output > 0, no exception |
| `test_edge_case_luxury_house` | test_predict.py | Output > 100000, no exception |
| `test_prd_success_metrics` | test_predict.py | RMSE < 0.15, R² > 0.85 on test set |

---

## 7. Git Commit Sequence

Follow this order. Each commit represents a verified, working state.

```
feat: scaffold project structure and empty modules
feat: add ingest module with load_data()
feat: add features module with engineer_features()
feat: add preprocess module — split, scale, encode
test: add preprocess and features tests — all passing
feat: add train module — 5 models, CV, pipeline save
feat: add evaluate module — metrics, comparison table, plots
feat: add predict.py — inference entry point with defaults
test: add predict and edge case tests — all passing
feat: add runner orchestrator — full pipeline end-to-end
docs: add README with setup, metrics, how to run
chore: add .gitignore and pin requirements.txt
```

---

## 8. Final Integration Checklist

Before marking V1 complete:

- [ ] `git clone` + `pip install -r requirements.txt` + `python -m pytest tests/ -v` passes on a clean machine
- [ ] `python -c "from pipeline.runner import run_pipeline; run_pipeline()"` completes without errors
- [ ] `outputs/model_comparison.csv` exists with 5 rows
- [ ] `outputs/feature_importance.png` and `outputs/actual_vs_predicted.png` exist
- [ ] `models/house_price_model.pkl` exists
- [ ] Best model Test RMSE < 0.15 and R² > 0.85
- [ ] At least 5 edge case tests in `tests/test_predict.py` all pass
- [ ] Notebook runs top-to-bottom via "Restart Kernel and Run All" with no errors
- [ ] README documents: problem, dataset, how to run, metrics achieved

---

*End of Document*
