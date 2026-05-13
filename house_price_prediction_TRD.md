# Technical Requirements Document
## House Price Prediction Model — V1

**Document Version:** 1.0
**Role:** Senior Backend Architect
**Status:** Draft — Ready for Engineering Review
**Companion Document:** PRD v1.0
**Last Updated:** April 2026

---

## 1. System Architecture Overview

### Architecture Style: Modular Monolith (V1)

V1 is a self-contained, offline-capable ML pipeline. There is no network dependency, no server process, and no persistent user session. The architecture is a single-process Python application structured as a set of clearly separated modules that can be individually tested and later decomposed into services if V2 introduces an API layer.

```
┌─────────────────────────────────────────────────────────────┐
│                        Entry Point                          │
│              notebook.ipynb  /  main.py (CLI)               │
└───────────────────────┬─────────────────────────────────────┘
                        │
          ┌─────────────▼─────────────┐
          │       Orchestrator        │
          │   pipeline/runner.py      │
          └──┬──────┬──────┬──────────┘
             │      │      │
    ┌────────▼─┐ ┌──▼───┐ ┌▼──────────┐
    │  Data    │ │Model │ │Evaluation │
    │  Module  │ │Module│ │  Module   │
    └────────┬─┘ └──┬───┘ └┬──────────┘
             │      │      │
          ┌──▼──────▼──────▼──┐
          │   Artefacts Layer  │
          │  models/  outputs/ │
          └────────────────────┘
```

### Key Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Architecture style | Modular monolith | V1 has no concurrent users; microservices would add infra overhead with zero benefit |
| Execution environment | Jupyter Notebook + importable modules | Satisfies both portfolio presentation and programmatic reuse |
| Model serialisation | joblib (.pkl) | Native sklearn integration; faster than pickle for NumPy arrays |
| Data storage | Flat file (CSV / sklearn built-in) | No live data requirements in V1; a database would be premature |
| API layer | None in V1 | Deferred to V2; adding FastAPI later requires no changes to core modules |
| Dependency management | pip + requirements.txt | Sufficient for a single-environment project; Docker deferred to V2 |

---

## 2. Project Structure

```
house-price-prediction/
│
├── data/
│   ├── raw/                    # Original dataset (CSV or auto-downloaded)
│   └── processed/              # Cleaned, feature-engineered dataset
│
├── pipeline/
│   ├── __init__.py
│   ├── ingest.py               # Data loading and initial validation
│   ├── preprocess.py           # Cleaning, encoding, scaling
│   ├── features.py             # Feature engineering logic
│   ├── train.py                # Model training and cross-validation
│   ├── evaluate.py             # Metrics, plots, comparison table
│   └── runner.py               # Orchestrates full pipeline end-to-end
│
├── models/
│   └── house_price_model.pkl   # Serialised sklearn Pipeline (gitignored if large)
│
├── outputs/
│   ├── model_comparison.csv    # RMSE / R² table across all models
│   ├── feature_importance.png  # Feature importance chart
│   └── actual_vs_predicted.png # Scatter plot
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_features.py
│   └── test_predict.py         # Includes edge case assertions
│
├── notebook.ipynb              # Primary deliverable — full pipeline, inline outputs
├── predict.py                  # Standalone predict_price() entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 3. Frontend Responsibilities

> V1 has no frontend. The "interface" is the Jupyter Notebook.

### Notebook as Presentation Layer

The notebook (`notebook.ipynb`) serves as the V1 frontend. Its responsibilities are:

- **Narrative structure** — markdown cells explain every decision (why log-transform, why this model, what the metric means)
- **Inline visualisations** — EDA plots, correlation heatmap, feature importance, actual vs predicted — all render without external tooling
- **Reproducibility guarantee** — `Run All` from top to bottom produces identical outputs on any machine with the correct dependencies
- **Predict interface** — a dedicated final cell demonstrates `predict_price()` with multiple input examples including edge cases

### Notebook Cell Structure (Required Sections)

| Section | Cell Type | Content |
|---|---|---|
| Title & problem statement | Markdown | What this project does and why |
| Environment check | Code | Assert library versions |
| Data loading | Code + Markdown | Load dataset, show `.head()`, `.info()` |
| EDA | Code | Distribution, correlation, missing value plots |
| EDA findings | Markdown | Written interpretation of each visualisation |
| Preprocessing | Code | Step-by-step with comments |
| Feature engineering | Code | New features with justification |
| Model training | Code | All models in a loop |
| Model comparison | Code | Table + best model selection logic |
| Evaluation plots | Code | Feature importance, actual vs predicted |
| Edge case tests | Code | At least 5 predict calls with varied inputs |
| Conclusions | Markdown | What was learned, what would change in V2 |

### V2 Frontend Path (Not in scope now — documented for continuity)

When V2 introduces an API, the frontend becomes a minimal HTML form. Suggested stack at that point: plain HTML + Fetch API, or Streamlit for a Python-native option with zero JS requirement.

---

## 4. Backend Responsibilities

The backend is the Python pipeline. Each module has a single, clearly scoped responsibility.

### 4.1 `ingest.py` — Data Loading

**Responsibilities:**
- Load dataset from sklearn built-ins or a local CSV path
- Validate that required columns are present
- Return a raw, unmodified `pd.DataFrame`
- Log dataset shape and dtypes on load

**Interface:**
```python
def load_data(source: str = "sklearn") -> pd.DataFrame:
    """
    source: "sklearn" | path to CSV file
    Returns raw DataFrame. Raises FileNotFoundError or ValueError on bad input.
    """
```

**Constraints:**
- Must not modify data — transformation belongs in `preprocess.py`
- Must handle both the California Housing (sklearn) and Kaggle CSV formats

---

### 4.2 `preprocess.py` — Data Cleaning

**Responsibilities:**
- Impute missing values (numerical → median, categorical → mode or "None")
- Remove outliers using IQR or domain-defined thresholds
- Encode categorical variables (One-Hot Encoding via `pd.get_dummies`)
- Log-transform the target variable (`np.log1p`)
- Apply `StandardScaler` — fit on train only, transform on both splits
- Return `X_train, X_test, y_train, y_test` as NumPy arrays

**Interface:**
```python
def preprocess(
    df: pd.DataFrame,
    target_col: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, list[str]]:
    """
    Returns: X_train, X_test, y_train, y_test, fitted_scaler, feature_names
    """
```

**Critical constraint — data leakage prevention:**
```
scaler.fit_transform(X_train)   ← CORRECT
scaler.transform(X_test)        ← CORRECT
scaler.fit_transform(X_test)    ← NEVER — this is data leakage
```

---

### 4.3 `features.py` — Feature Engineering

**Responsibilities:**
- Create derived features before the train/test split
- Document every new feature with an inline comment explaining its rationale

**Required features (V1 minimum):**
```python
df["TotalSF"]     = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
df["HouseAge"]    = df["YrSold"] - df["YearBuilt"]
df["RemodelAge"]  = df["YrSold"] - df["YearRemodAdd"]
df["TotalBaths"]  = df["FullBath"] + (df["HalfBath"] * 0.5)
```

**Interface:**
```python
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts raw/cleaned DataFrame. Returns DataFrame with additional feature columns.
    Must be called before train/test split.
    """
```

---

### 4.4 `train.py` — Model Training

**Responsibilities:**
- Train all candidate models against the same train split
- Run 5-fold cross-validation for each model
- Select the best model by CV RMSE
- Wrap the best model in a full sklearn Pipeline (scaler + model)
- Save the pipeline to `models/house_price_model.pkl`

**Model registry (V1):**
```python
MODELS = {
    "LinearRegression":     LinearRegression(),
    "Ridge":                Ridge(alpha=10),
    "Lasso":                Lasso(alpha=0.001),
    "RandomForest":         RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting":     GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
}
```

**Interface:**
```python
def train_all(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str]
) -> dict[str, dict]:
    """
    Returns results dict: { model_name: { "cv_rmse": float, "cv_std": float, "model": fitted_estimator } }
    """

def save_best_model(results: dict, scaler: StandardScaler) -> Pipeline:
    """
    Wraps best model + scaler in sklearn Pipeline, saves to disk, returns Pipeline.
    """
```

---

### 4.5 `evaluate.py` — Metrics & Visualisation

**Responsibilities:**
- Compute RMSE and R² on test set for every model
- Generate and save model comparison table as CSV
- Generate and save feature importance chart (PNG)
- Generate and save actual vs predicted scatter plot (PNG)
- Print a formatted summary to stdout

**Interface:**
```python
def evaluate_all(results: dict, X_test, y_test, feature_names) -> pd.DataFrame:
    """Returns comparison DataFrame. Saves outputs/ artefacts as side effects."""
```

---

### 4.6 `predict.py` — Inference Entry Point

**Responsibilities:**
- Load the saved pipeline from disk
- Accept a raw property dict, convert to DataFrame, run prediction
- Reverse the log transformation to return a dollar value
- Handle missing keys in input with defaults (training-set medians)

**Interface:**
```python
def predict_price(input_dict: dict, model_path: str = "models/house_price_model.pkl") -> float:
    """
    input_dict: property attributes as key-value pairs
    Returns: predicted price in dollars (float)
    Raises: FileNotFoundError if model not found; ValueError if input is malformed
    """
```

---

## 5. Database Schema Proposal

### V1 — No Database Required

V1 uses flat files exclusively. A database at this stage would add a dependency with no benefit — there is no concurrent access, no user data, and no need for queries.

**V1 storage map:**

| Data | Format | Location |
|---|---|---|
| Raw dataset | CSV or sklearn in-memory | `data/raw/` |
| Processed dataset | CSV (optional cache) | `data/processed/` |
| Trained model | .pkl (joblib) | `models/` |
| Evaluation results | CSV | `outputs/model_comparison.csv` |
| Visualisation artefacts | PNG | `outputs/` |

---

### V2 Schema (Documented now to avoid costly redesign later)

When V2 introduces an API and logging of predictions, the following schema applies. Use **PostgreSQL** (not SQLite) — even for a small project, Postgres avoids a migration cost later and is available free on Supabase, Railway, and Render.

```sql
-- Stores each prediction request and its result
CREATE TABLE predictions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    input_features  JSONB NOT NULL,         -- raw input dict
    predicted_price NUMERIC(12, 2) NOT NULL,
    model_version   VARCHAR(32) NOT NULL,   -- e.g. "v1.0-gradient-boosting"
    source          VARCHAR(32) DEFAULT 'api'  -- 'api' | 'notebook' | 'test'
);

-- Stores metadata about each trained model artefact
CREATE TABLE model_versions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    version_tag     VARCHAR(32) NOT NULL UNIQUE,  -- e.g. "v1.0-gradient-boosting"
    algorithm       VARCHAR(64) NOT NULL,
    test_rmse       NUMERIC(8, 5),
    test_r2         NUMERIC(5, 4),
    cv_rmse         NUMERIC(8, 5),
    cv_std          NUMERIC(8, 5),
    artefact_path   TEXT,                   -- path or S3 URI to .pkl
    is_active       BOOLEAN DEFAULT false   -- only one model active at a time
);
```

**Index strategy (V2):**
```sql
CREATE INDEX idx_predictions_created_at ON predictions(created_at DESC);
CREATE INDEX idx_predictions_model_version ON predictions(model_version);
```

---

## 6. Authentication Strategy

### V1 — No Authentication

V1 is a local offline tool. There are no users, no sessions, and no data that requires protection. Authentication would be meaningless overhead.

---

### V2 Authentication Plan (Documented to avoid ad-hoc decisions later)

When a public API endpoint is introduced, use the following strategy:

| Layer | Approach | Rationale |
|---|---|---|
| API authentication | API key in `Authorization` header (`Bearer <key>`) | Stateless, simple, no session management needed for a single-user or small-team tool |
| Key storage | Environment variable (`HOUSE_PRICE_API_KEY`) | Never hardcoded; loaded via `python-dotenv` |
| Key rotation | Manual in V2, automated in V3 | Rotation overhead not justified until there are multiple consumers |
| HTTPS | Enforced at reverse proxy (Nginx / Caddy) | Never terminate TLS in the application layer |
| Rate limiting | 100 requests / minute per key (Nginx or FastAPI middleware) | Prevents abuse without requiring a full auth service |

**What is explicitly NOT used in V2:**
- OAuth2 / JWT — unnecessary complexity for a single-service tool with no third-party login requirement
- Session cookies — the API is stateless by design
- Role-based access control — there is only one role (API consumer) in V2

---

## 7. Third-Party Dependencies

### V1 Runtime Dependencies

| Package | Version (pin) | Purpose | Risk |
|---|---|---|---|
| `pandas` | `>=2.0, <3.0` | Data manipulation and DataFrame operations | Low — stable API |
| `numpy` | `>=1.24, <2.0` | Numerical operations, array handling | Low — stable API |
| `scikit-learn` | `>=1.3, <2.0` | ML models, preprocessing, pipeline, metrics | Low — well-maintained |
| `matplotlib` | `>=3.7, <4.0` | Base plotting engine | Low |
| `seaborn` | `>=0.12, <1.0` | Statistical visualisations | Low |
| `joblib` | `>=1.3` | Model serialisation (bundled with sklearn) | None — already a sklearn dep |
| `jupyter` | `>=1.0` | Notebook runtime | Low |

**`requirements.txt` (pinned for reproducibility):**
```
pandas>=2.0,<3.0
numpy>=1.24,<2.0
scikit-learn>=1.3,<2.0
matplotlib>=3.7,<4.0
seaborn>=0.12,<1.0
joblib>=1.3
jupyter>=1.0
```

### No External APIs, No SaaS, No Paid Services in V1

This is a hard constraint. V1 must be fully runnable offline with no accounts, tokens, or network calls required.

---

### V2 Additional Dependencies (Planned)

| Package | Purpose |
|---|---|
| `fastapi` | REST API framework |
| `uvicorn` | ASGI server |
| `pydantic` | Input validation and schema enforcement |
| `python-dotenv` | Environment variable management |
| `psycopg2-binary` | PostgreSQL driver |
| `sqlalchemy` | ORM for database interaction |

---

## 8. Scalability Considerations

### Honest V1 Scalability Assessment

V1 does not need to scale. It runs once on one machine, processes ~1,500 rows, and completes in under 60 seconds. The scalability section exists to ensure architectural decisions made now do not create migration debt if the project grows.

---

### Design Decisions That Enable Future Scale

| Decision | How it helps later |
|---|---|
| **Pure functions in each module** | Functions with no global state are trivially parallelisable and testable |
| **sklearn Pipeline as the model wrapper** | Adding preprocessing steps or swapping models requires one-line changes, not refactors |
| **Input dict → predict function interface** | This exact interface maps directly onto a FastAPI `POST /predict` endpoint — no rework needed |
| **V2 schema uses JSONB for input features** | Allows querying logged predictions without schema migrations as feature sets evolve |
| **Model versioning field in schema** | Enables A/B testing of models in V3 without breaking the prediction log |
| **No hardcoded column names** | Column lists passed as parameters — swapping datasets requires config changes, not code changes |

---

### Scalability Ceiling by Version

| Version | Concurrent Users | Request Volume | Infrastructure |
|---|---|---|---|
| V1 | 1 (local) | N/A | Laptop |
| V2 (API) | ~10 | ~1,000 req/day | Single VPS (2 vCPU, 2 GB RAM) |
| V3 (if needed) | ~100 | ~100,000 req/day | Load-balanced containers, Postgres connection pooling (PgBouncer) |

> **Note:** A single Gradient Boosting inference call takes ~2ms. A single-core V2 server comfortably handles hundreds of requests per second with no architectural changes — horizontal scaling is not a concern until well beyond portfolio-project usage.

---

### What to Avoid (Overengineering Warnings)

| Temptation | Why to avoid it in V1–V2 |
|---|---|
| Kubernetes / container orchestration | Adds weeks of infra work for a tool with at most 10 simultaneous users |
| Redis caching layer | Inference is 2ms — caching saves nothing measurable |
| Celery / async task queue | Predictions are synchronous and fast; a queue adds latency, not removes it |
| Feature store (Feast, Tecton) | Appropriate at 100+ features and daily retraining; not at 30 features and manual retraining |
| MLflow / model registry | Useful at team scale; a `model_versions` table in Postgres is sufficient through V3 |
| Microservices | A preprocessing service, a model service, and an API service with message queues between them — for a tool that runs one model and serves one endpoint — is pure overhead |

---

## 9. Testing Strategy

### V1 Test Coverage (Required)

| Test File | What it tests |
|---|---|
| `test_preprocess.py` | Missing value imputation, scaler fit/transform separation, output shapes |
| `test_features.py` | Derived feature calculations, null handling in feature engineering |
| `test_predict.py` | Edge case inputs, output is positive float, model loads correctly, missing keys use defaults |

**Run tests:**
```bash
pip install pytest
pytest tests/ -v
```

### Critical Test: Data Leakage Guard

```python
def test_scaler_not_fit_on_test():
    """Scaler fitted on train data must not be re-fit on test data."""
    X_train, X_test, y_train, y_test, scaler, _ = preprocess(load_data())
    # Mean of test set under train-fitted scaler should NOT be ~0
    # If it is ~0, the scaler was incorrectly re-fit on test data
    test_mean = np.abs(X_test.mean(axis=0)).mean()
    assert test_mean > 0.01, "Scaler may have been fit on test data (data leakage)"
```

---

## 10. Development Environment

```bash
# 1. Clone and set up
git clone https://github.com/your-username/house-price-prediction
cd house-price-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python -c "from pipeline.runner import run_pipeline; run_pipeline()"

# 4. Or open the notebook
jupyter notebook notebook.ipynb

# 5. Run tests
pytest tests/ -v

# 6. Make a prediction
python predict.py
```

---

## 11. .gitignore (Required Entries)

```
venv/
__pycache__/
*.pyc
.env
models/house_price_model.pkl    # Large binary — share via release or instructions
data/raw/*.csv                  # If using Kaggle data (license restrictions)
outputs/*.png                   # Regenerated on each run
.ipynb_checkpoints/
```

---

*End of Document*
