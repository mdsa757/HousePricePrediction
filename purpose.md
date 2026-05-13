# House Price Prediction Project - Complete File Purpose Guide

## Project Overview
This is a **House Price Prediction System (V2)** that uses machine learning to predict property valuations. It provides an API backend with explainability features, a web-based UI, and comprehensive data pipeline for model training and evaluation.

---

## Directory Tree Structure

```
HousePricePrediction/
│
├── 📄 fix_data.py                                    [Script: Data Generation]
├── 📄 housing.csv                                    [Dataset: Raw Training Data]
├── 📄 README_V2.md                                   [Documentation: Setup & Overview]
├── 📄 requirements.txt                               [Configuration: Python Dependencies]
├── 📄 run_server.py                                  [Entry Point: API Server Launcher]
├── 📄 run_training.py                                [Entry Point: Model Training Launcher]
├── 📄 house_price_prediction_implementation_roadmap.md [Documentation: Implementation Plan]
├── 📄 house_price_prediction_PRD.md                  [Documentation: Product Requirements]
├── 📄 house_price_prediction_TRD.md                  [Documentation: Technical Requirements]
├── 📄 house_price_v2_agent_handover.md               [Documentation: Agent Handover Notes]
│
├── 📁 api/                                           [API Backend Module]
│   ├── 📄 __init__.py                                [Python Package Marker]
│   ├── 📄 main.py                                    [FastAPI Application & Routing]
│   ├── 📄 schemas.py                                 [Request/Response Data Models]
│   ├── 📁 routes/                                    [API Route Handlers]
│   │   ├── 📄 __init__.py                            [Python Package Marker]
│   │   ├── 📄 health.py                              [Health Check Endpoint]
│   │   └── 📄 predict.py                             [Prediction Endpoint with SHAP]
│   └── 📁 __pycache__/                               [Compiled Python Cache]
│
├── 📁 data/                                          [Data Management]
│   ├── 📁 raw/                                       [Raw Dataset Storage]
│   │   └── 📄 housing.csv                            [Original Ames Housing Dataset]
│   └── 📁 processed/                                 [Processed Data (Empty)]
│
├── 📁 explainability/                                [Model Explainability Module]
│   ├── 📄 __init__.py                                [Python Package Marker]
│   ├── 📄 shap_explainer.py                          [SHAP Explainability Engine]
│   └── 📁 __pycache__/                               [Compiled Python Cache]
│
├── 📁 frontend/                                      [Web User Interface]
│   └── 📄 index.html                                 [Single-Page Application UI]
│
├── 📁 models/                                        [Trained Model Artifacts]
│   ├── 📄 best_params.json                           [Best Hyperparameters]
│   ├── 📄 house_price_model.pkl                      [Trained XGBoost Primary Model]
│   ├── 📄 house_price_lower.pkl                      [Quantile Model (10th Percentile)]
│   └── 📄 house_price_upper.pkl                      [Quantile Model (90th Percentile)]
│
├── 📁 outputs/                                       [Training Output Artifacts]
│   ├── 📄 actual_vs_predicted.png                    [Visualization: Predictions Plot]
│   └── 📄 feature_importance.png                     [Visualization: Feature Importance]
│
├── 📁 pipeline/                                      [ML Training Pipeline Module]
│   ├── 📄 __init__.py                                [Python Package Marker]
│   ├── 📄 runner.py                                  [Pipeline Orchestrator]
│   ├── 📄 ingest.py                                  [Data Loading & Ingestion]
│   ├── 📄 preprocess.py                              [Data Preprocessing & Scaling]
│   ├── 📄 features.py                                [Feature Engineering]
│   ├── 📄 train.py                                   [Model Training Logic]
│   ├── 📄 evaluate.py                                [Model Evaluation & Metrics]
│   └── 📁 __pycache__/                               [Compiled Python Cache]
│
├── 📁 tests/                                         [Unit Tests]
│   ├── 📄 __init__.py                                [Python Package Marker]
│   ├── 📄 test_api.py                                [API Endpoint Tests]
│   ├── 📄 test_pipeline.py                           [Pipeline Integration Tests]
│   ├── 📄 test_shap.py                               [SHAP Explainability Tests]
│   └── 📁 __pycache__/                               [Compiled Python Cache]
│
├── 📁 tuning/                                        [Hyperparameter Tuning Module]
│   ├── 📄 __init__.py                                [Python Package Marker]
│   ├── 📄 tune.py                                    [Optuna Hyperparameter Search]
│   └── 📁 __pycache__/                               [Compiled Python Cache]
│
├── 📁 house-price-prediction/                        [Alternate Implementation/Development]
│   ├── 📄 create_notebook.py                         [Jupyter Notebook Generator]
│   ├── 📄 notebook.ipynb                             [Interactive Jupyter Notebook]
│   ├── 📄 predict.py                                 [Standalone Prediction Script]
│   ├── 📄 README.md                                  [Sub-module Documentation]
│   ├── 📄 requirements.txt                           [Sub-module Dependencies]
│   ├── 📄 tune_xgboost.py                            [Alternative XGBoost Tuning]
│   ├── 📄 .gitignore                                 [Git Ignore Rules]
│   ├── 📁 models/                                    [Sub-module Models]
│   ├── 📁 outputs/                                   [Sub-module Outputs]
│   ├── 📁 pipeline/                                  [Sub-module Pipeline]
│   ├── 📁 tests/                                     [Sub-module Tests]
│   └── 📁 catboost_info/                             [CatBoost Training Logs]
│
├── 📁 temp_extract/                                  [Temporary Extraction Directory]
│   └── 📁 house-price-prediction/                    [Extracted Alternative Code]
│
└── 📁 .pytest_cache/                                 [PyTest Cache Directory]
```

---

## Detailed File Descriptions by Category

### 🔧 ROOT LEVEL - Configuration & Entry Points

#### `run_server.py`
**Purpose**: Launch the FastAPI development server for the REST API  
**Functionality**: 
- Starts the server on `http://localhost:8000`
- Enables auto-reload for development
- Serves both API endpoints and frontend UI
**Used By**: User running `python run_server.py` to start the application
**Dependencies**: FastAPI, Uvicorn

#### `run_training.py`
**Purpose**: CLI entry point for model training and hyperparameter tuning  
**Functionality**:
- Orchestrates the full training pipeline
- Optional: Runs Optuna hyperparameter tuning before training
- Configurable number of tuning trials
**Used By**: Data scientists running `python run_training.py --tune --trials 50`
**Parameters**: `--tune`, `--trials`, `--csv`

#### `fix_data.py`
**Purpose**: Generate a synthetic Ames Housing dataset for reproducible testing  
**Functionality**:
- Creates a realistic synthetic dataset with 2,919 records
- Generates correlated features for realistic predictions
- Includes continuous features (GrLivArea, YearBuilt, etc.) and categorical (Neighborhood, BldgType)
**Used By**: Testing and validation when real data is unavailable
**Dataset Size**: 2,919 rows (matches Ames Housing dataset size)

#### `requirements.txt`
**Purpose**: Specify Python package dependencies for the project  
**Contents**: Lists all required libraries (FastAPI, XGBoost, SHAP, Optuna, pandas, scikit-learn, etc.)
**Used By**: `pip install -r requirements.txt` to set up the environment

#### `housing.csv`
**Purpose**: Original Ames Housing dataset for training  
**Format**: CSV with real estate features and sale prices
**Size**: ~2,900 rows with 80+ features
**Location**: Root and also in `data/raw/`
**Used By**: All training and evaluation pipelines

---

### 📚 ROOT LEVEL - Documentation

#### `README_V2.md`
**Purpose**: Comprehensive project setup and overview documentation  
**Contents**:
- V2 feature highlights (API, UI, SHAP, confidence intervals, tuning)
- V1 baseline results (RMSE: 0.12853, R²: 0.8689)
- Step-by-step setup instructions
- API endpoint reference
- Quick start commands
**Audience**: New developers and users

#### `house_price_prediction_PRD.md`
**Purpose**: Product Requirements Document - high-level project goals and features  
**Contents**: Business requirements, user stories, success metrics
**Audience**: Product managers and stakeholders

#### `house_price_prediction_TRD.md`
**Purpose**: Technical Requirements Document - architecture and technical specifications  
**Contents**: System design, component architecture, technical constraints
**Audience**: Technical leads and developers

#### `house_price_prediction_implementation_roadmap.md`
**Purpose**: Implementation plan and development timeline  
**Contents**: Development phases, milestones, task breakdown
**Audience**: Project managers and developers

#### `house_price_v2_agent_handover.md`
**Purpose**: Agent handover notes for project continuity  
**Contents**: Context and status for AI agents continuing development
**Audience**: Development team and AI assistants

---

### 🌐 API Module (`api/`)
**Purpose**: FastAPI backend providing REST API for predictions with explainability

#### `api/__init__.py`
**Purpose**: Marks the `api` directory as a Python package

#### `api/main.py`
**Purpose**: FastAPI application setup and configuration  
**Functionality**:
- Creates FastAPI app instance with title and version
- Registers all route handlers (health, predict)
- Configures CORS for frontend requests
- Serves frontend UI at root path (`/`)
- Auto-generates API documentation at `/docs`
**Key Routes**: 
- `GET /`: Serves frontend HTML
- `GET /health`: Health check
- `POST /api/predict`: Make predictions

#### `api/schemas.py`
**Purpose**: Define request and response data models using Pydantic  
**Contains**:
- `PropertyInput`: Input schema for prediction requests (all fields optional)
  - Continuous fields: GrLivArea, TotalBsmtSF, GarageArea, etc.
  - Categorical fields: Neighborhood, BldgType, HouseStyle, etc.
  - Missing values auto-filled with training medians
- `SHAPContribution`: Model for SHAP feature contributions
- Response models for predictions and confidence intervals
**Used By**: API validation and documentation

#### `api/routes/__init__.py`
**Purpose**: Marks the `routes` directory as a Python package

#### `api/routes/health.py`
**Purpose**: Health check endpoint for monitoring  
**Endpoint**: `GET /health`
**Response**: Status confirmation and model availability
**Used By**: Load balancers and monitoring systems

#### `api/routes/predict.py`
**Purpose**: Main prediction endpoint with SHAP explainability  
**Endpoint**: `POST /api/predict`
**Functionality**:
- Accepts property features (handles missing values)
- Returns point prediction
- Provides confidence intervals (10th-90th percentile)
- Calculates top 5 SHAP contributions for model explainability
**Response Format**:
```json
{
  "prediction": 12.5,
  "prediction_lower": 12.0,
  "prediction_upper": 12.9,
  "top_contributions": [
    {"feature": "GrLivArea", "contribution": 0.45}
  ]
}
```

---

### 💾 Data Module (`data/`)
**Purpose**: Organize raw and processed data

#### `data/raw/housing.csv`
**Purpose**: Original Ames Housing dataset  
**Contents**: Real estate features and sale prices from Ames, Iowa
**Used By**: Training pipeline

#### `data/processed/`
**Purpose**: Placeholder for preprocessed data output  
**Status**: Currently empty (preprocessing happens in-memory)

---

### 🔍 Explainability Module (`explainability/`)
**Purpose**: Generate SHAP explanations for model predictions

#### `explainability/__init__.py`
**Purpose**: Marks the `explainability` directory as a Python package

#### `explainability/shap_explainer.py`
**Purpose**: SHAP value calculation and feature contribution ranking  
**Functionality**:
- Loads trained model
- Calculates SHAP values for instances
- Identifies top contributing features
- Ranks contributions by absolute magnitude
**Used By**: Prediction API to provide explanations
**Output**: Feature names and contribution values for frontend display

---

### 🎨 Frontend Module (`frontend/`)
**Purpose**: Web user interface for property valuation

#### `frontend/index.html`
**Purpose**: Single-Page Application (SPA) for interactive predictions  
**Functionality**:
- Form for entering property features
- Makes API calls to `/api/predict`
- Displays predictions and confidence intervals
- Shows top SHAP feature contributions
- Mimics a real estate valuation calculator
**Served By**: FastAPI at root path (`/`)
**Technologies**: HTML, CSS, JavaScript

---

### 🤖 ML Pipeline Module (`pipeline/`)
**Purpose**: Orchestrate the complete ML training workflow

#### `pipeline/__init__.py`
**Purpose**: Marks the `pipeline` directory as a Python package

#### `pipeline/runner.py`
**Purpose**: Orchestrate the complete training pipeline  
**Workflow**:
1. Load data (`pipeline.ingest`)
2. Preprocess data (`pipeline.preprocess`)
3. Train models (`pipeline.train`)
4. Evaluate models (`pipeline.evaluate`)
5. Generate visualizations (feature importance, actual vs predicted)
**Output**: Trained models saved to `models/`, plots to `outputs/`
**Called By**: `run_training.py`

#### `pipeline/ingest.py`
**Purpose**: Load and prepare data for training  
**Functionality**:
- Reads CSV dataset
- Validates data integrity
- Handles missing values
- Performs initial data exploration
**Output**: Pandas DataFrame ready for preprocessing

#### `pipeline/preprocess.py`
**Purpose**: Data preprocessing and feature engineering  
**Functionality**:
- Feature selection (critical features for prediction)
- Encoding categorical variables (label encoding)
- Scaling/normalization of continuous features
- Handling missing values with training medians
- Train/test split (80/20)
**Output**: Preprocessed training/test data with metadata

#### `pipeline/features.py`
**Purpose**: Feature engineering utilities  
**Functionality**:
- Define feature groups and importance
- Feature transformation logic
- Custom feature creation from raw inputs
**Used By**: Preprocessing pipeline

#### `pipeline/train.py`
**Purpose**: Train the primary model and quantile models  
**Models Trained**:
1. **Primary Model**: XGBoost for mean price predictions
   - Hyperparameters tuned by Optuna
   - Objective: Minimize RMSE on log-scale prices
2. **Lower Quantile Model** (10th percentile): For confidence interval lower bound
3. **Upper Quantile Model** (90th percentile): For confidence interval upper bound
**Output**: 3 trained models saved to `models/`
**Metrics**: RMSE, R², cross-validation scores

#### `pipeline/evaluate.py`
**Purpose**: Model evaluation and visualization  
**Functionality**:
- Calculate performance metrics (RMSE, R², MAE)
- Cross-validation scoring
- Generate actual vs predicted scatter plot
- Generate feature importance plot
**Outputs**:
- `outputs/actual_vs_predicted.png`: Shows prediction accuracy
- `outputs/feature_importance.png`: Shows which features matter most
- Console metrics output

---

### 📊 Models Module (`models/`)
**Purpose**: Store trained model artifacts

#### `models/best_params.json`
**Purpose**: Store best hyperparameters from Optuna tuning  
**Contents**: JSON with optimal XGBoost parameters
**Example**:
```json
{
  "learning_rate": 0.05,
  "max_depth": 6,
  "n_estimators": 200
}
```

#### `models/house_price_model.pkl`
**Purpose**: Serialized primary XGBoost model  
**Function**: Mean price predictions
**Size**: ~5-50 MB depending on model complexity
**Format**: Python pickle (.pkl)
**Loaded By**: API predictions, evaluation

#### `models/house_price_lower.pkl`
**Purpose**: Serialized XGBoost model for 10th percentile predictions  
**Function**: Lower bound confidence interval
**Interpretation**: 90% of actual prices are above this prediction

#### `models/house_price_upper.pkl`
**Purpose**: Serialized XGBoost model for 90th percentile predictions  
**Function**: Upper bound confidence interval
**Interpretation**: 90% of actual prices are below this prediction

---

### 📈 Outputs Module (`outputs/`)
**Purpose**: Store generated visualizations and analysis

#### `outputs/actual_vs_predicted.png`
**Purpose**: Scatter plot of predictions vs actual test prices  
**Shows**: Model accuracy, bias, spread
**Used By**: Model evaluation reporting

#### `outputs/feature_importance.png`
**Purpose**: Bar chart ranking features by importance  
**Shows**: Which property features most influence price predictions
**Used By**: Business insights and model interpretation

#### `outputs/model_comparison.csv`
**Purpose**: Comparison of different model performances  
**Contains**: RMSE, R², MAE for multiple algorithms
**Used By**: Model selection and documentation

---

### 🧪 Tests Module (`tests/`)
**Purpose**: Unit and integration tests for project components

#### `tests/__init__.py`
**Purpose**: Marks the `tests` directory as a Python package

#### `tests/test_api.py`
**Purpose**: Test API endpoint functionality  
**Tests**:
- Health check endpoint
- Prediction endpoint with sample input
- Response format validation
- Error handling for invalid inputs
**Tools**: pytest, httpx

#### `tests/test_pipeline.py`
**Purpose**: Test ML pipeline components  
**Tests**:
- Data loading and ingestion
- Preprocessing logic
- Train/test split correctness
- Model training completion
- Evaluation metrics calculation
**Tools**: pytest, unittest

#### `tests/test_shap.py`
**Purpose**: Test SHAP explainability calculations  
**Tests**:
- SHAP values computation
- Feature ranking accuracy
- Contribution magnitudes
**Tools**: pytest, shap

---

### ⚙️ Tuning Module (`tuning/`)
**Purpose**: Hyperparameter optimization using Optuna

#### `tuning/__init__.py`
**Purpose**: Marks the `tuning` directory as a Python package

#### `tuning/tune.py`
**Purpose**: Optuna hyperparameter search framework  
**Functionality**:
- Define hyperparameter search space (learning rate, max_depth, n_estimators)
- Objective function for optimization
- Cross-validation scoring
- Best parameters selection
- Saves best parameters to `models/best_params.json`
**Optimization Metric**: Minimize RMSE on cross-validation
**Default Trials**: 50 (configurable)
**Called By**: `run_training.py --tune`

---

### 🏚️ Alternate Implementation Module (`house-price-prediction/`)
**Purpose**: Alternative implementation/development environment

#### `house-price-prediction/create_notebook.py`
**Purpose**: Generate Jupyter notebooks programmatically

#### `house-price-prediction/notebook.ipynb`
**Purpose**: Interactive Jupyter notebook for exploration and development

#### `house-price-prediction/predict.py`
**Purpose**: Standalone prediction script (alternative to API)

#### `house-price-prediction/tune_xgboost.py`
**Purpose**: Alternative hyperparameter tuning implementation

#### `house-price-prediction/pipeline/`, `tests/`, `models/`
**Purpose**: Mirrored directory structure for this alternate implementation

---

### 📁 Cache & Temporary Directories

#### `.pytest_cache/`
**Purpose**: PyTest cache for faster test execution  
**Auto-generated**: By pytest during test runs
**Safe to Delete**: Yes, automatically regenerated

#### `temp_extract/`
**Purpose**: Temporary extraction/backup directory  
**Contents**: Extracted copy of alternate implementation
**Status**: Can be removed if not needed

#### `__pycache__/` (Multiple locations)
**Purpose**: Compiled Python bytecode cache  
**Auto-generated**: By Python interpreter
**Safe to Delete**: Yes, automatically regenerated when needed

---

## 🔄 Data Flow Architecture

```
User Input (Frontend/API)
    ↓
API Route Handler (api/routes/predict.py)
    ↓
Schema Validation (api/schemas.py)
    ↓
Preprocessing (pipeline/preprocess.py)
    ↓
Model Prediction (models/*.pkl)
    ↓
SHAP Explanation (explainability/shap_explainer.py)
    ↓
Response with Prediction + Intervals + Explanations
    ↓
Frontend Display (frontend/index.html)
```

---

## 🚀 Execution Workflows

### Training Workflow
```
run_training.py (optional: --tune)
    ↓
pipeline/runner.py
    ↓
[1] pipeline/ingest.py → Load data/raw/housing.csv
[2] pipeline/preprocess.py → Feature engineering
[3] pipeline/train.py → Train 3 models
[4] pipeline/evaluate.py → Metrics & plots
    ↓
Output: models/*.pkl + outputs/
```

### Prediction Workflow
```
HTTP POST /api/predict with PropertyInput
    ↓
api/routes/predict.py
    ↓
[1] Load models/house_price_model.pkl
[2] Preprocess input (same as training)
[3] Generate predictions (mean + quantiles)
[4] Calculate SHAP values
[5] Return JSON response
    ↓
Frontend displays results
```

---

## 📋 Key Statistics

| Aspect | Details |
|--------|---------|
| **Primary Language** | Python 3.x |
| **ML Framework** | XGBoost |
| **API Framework** | FastAPI + Uvicorn |
| **Explainability** | SHAP (SHapley Additive exPlanations) |
| **Hyperparameter Tuning** | Optuna |
| **Dataset** | Ames Housing (2,919 records) |
| **Model Performance** | RMSE: ~0.128, R²: ~0.869 |
| **Confidence Intervals** | 10th-90th percentile bounds |
| **Feature Count** | 40+ engineered features |
| **Frontend** | Single HTML page (SPA) |

---

## 🛠️ Dependencies Overview

**Core ML/Data**:
- `pandas`: Data manipulation
- `numpy`: Numerical computing
- `scikit-learn`: Preprocessing & evaluation
- `xgboost`: Gradient boosting model
- `shap`: Model explainability
- `optuna`: Hyperparameter optimization

**API & Web**:
- `fastapi`: REST API framework
- `uvicorn`: ASGI server
- `pydantic`: Data validation

**Testing**:
- `pytest`: Testing framework
- `httpx`: HTTP client for API testing

---

## 📝 Summary

This House Price Prediction project is a **production-ready ML system** with:
- ✅ Full training pipeline with hyperparameter tuning
- ✅ REST API with real-time predictions
- ✅ Model explainability (SHAP values)
- ✅ Confidence intervals for predictions
- ✅ Web-based user interface
- ✅ Comprehensive test coverage
- ✅ Clear documentation and project structure

Each file serves a specific purpose in this integrated system, from data ingestion through model training to API serving and user interface.
