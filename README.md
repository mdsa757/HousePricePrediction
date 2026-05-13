# 🏠 House Price Prediction System (V2)

A production-ready Machine Learning system that predicts property sale prices using XGBoost, served through a FastAPI REST API with SHAP explainability, confidence intervals, and a web-based UI.

> 🤖 **About This Project** — This project was built entirely through **AI-assisted development** as part of my learning journey in **AI building, prompt engineering, and agentic workflows**. Every component — from the ML pipeline to the API — was designed, iterated, and refined by working with AI agents across multiple sessions. Files like `house_price_v2_agent_handover.md` are part of that workflow, used to pass context between AI sessions (not between human team members).

---

## 📌 Table of Contents

- [Overview](#overview)
- [What I Learned](#what-i-learned)
- [Features](#features)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Model Performance](#model-performance)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Data Flow](#data-flow)
- [Running Tests](#running-tests)

---

## Overview

This system takes property features as input (square footage, year built, neighborhood, etc.) and returns:
- A predicted sale price
- A confidence interval (10th–90th percentile range)
- SHAP-based explanations showing which features drove the prediction

Built on the **Ames Housing Dataset** (2,919 records, 80+ features), this project covers the full ML lifecycle — from raw data ingestion to a live REST API.

---

## What I Learned

This project was my hands-on playground for learning:

- **Prompt Engineering** — Writing precise, structured prompts to guide AI in building real software
- **Agentic Workflows** — Using AI agents across multi-session development with handover context files
- **AI-Assisted Coding** — Collaborating with AI to architect, debug, and iterate on a full ML system
- **ML Fundamentals** — Understanding the pipeline from raw data → feature engineering → model training → evaluation
- **API Development** — Building and structuring a FastAPI backend with proper schemas and routes
- **Software Engineering Practices** — Project structure, test writing, documentation, and Git workflows

> The `house_price_v2_agent_handover.md`, `*PRD.md`, `*TRD.md`, and `*roadmap.md` files are documents generated during the AI-assisted development process — they capture requirements, technical decisions, and session context used to guide the AI across multiple conversations.

---

## Features

- **XGBoost Model** — Primary gradient boosting model for price prediction
- **Confidence Intervals** — Upper and lower quantile models for prediction bounds
- **SHAP Explainability** — Per-prediction feature contribution breakdown
- **Optuna Hyperparameter Tuning** — Automated search for optimal model parameters
- **FastAPI Backend** — High-performance REST API with auto-generated docs
- **Single-Page Web UI** — Intuitive frontend for non-technical users
- **Full Test Coverage** — Unit and integration tests for API, pipeline, and SHAP

---

## Project Structure

```
HousePricePrediction/
│
├── run_server.py              # Entry point: starts FastAPI server
├── run_training.py            # Entry point: runs full training pipeline
├── fix_data.py                # Generates synthetic Ames Housing dataset
├── housing.csv                # Raw dataset
├── requirements.txt           # Python dependencies
│
│   ── AI Development Documents ──
├── house_price_prediction_PRD.md                    # Product requirements (AI-generated)
├── house_price_prediction_TRD.md                    # Technical requirements (AI-generated)
├── house_price_prediction_implementation_roadmap.md # Dev roadmap (AI-generated)
├── house_price_v2_agent_handover.md                 # Agent session handover context
│
├── api/                       # FastAPI backend
│   ├── main.py                # App setup, CORS, routing
│   ├── schemas.py             # Pydantic request/response models
│   └── routes/
│       ├── health.py          # GET /health
│       └── predict.py         # POST /api/predict (with SHAP)
│
├── pipeline/                  # ML training pipeline
│   ├── runner.py              # Orchestrates full pipeline
│   ├── ingest.py              # Data loading
│   ├── preprocess.py          # Cleaning, scaling, encoding
│   ├── features.py            # Feature engineering
│   ├── train.py               # Model training (main + quantile models)
│   └── evaluate.py            # Metrics and output plots
│
├── explainability/
│   └── shap_explainer.py      # SHAP value computation engine
│
├── tuning/
│   └── tune.py                # Optuna hyperparameter search
│
├── models/                    # Saved trained models
│   ├── best_params.json       # Best hyperparameters from tuning
│   ├── house_price_model.pkl  # Primary XGBoost model
│   ├── house_price_lower.pkl  # 10th percentile quantile model
│   └── house_price_upper.pkl  # 90th percentile quantile model
│
├── data/
│   └── raw/housing.csv        # Raw dataset storage
│
├── outputs/                   # Training visualizations
│   ├── actual_vs_predicted.png
│   └── feature_importance.png
│
├── frontend/
│   └── index.html             # Single-page web application
│
└── tests/
    ├── test_api.py            # API endpoint tests
    ├── test_pipeline.py       # Pipeline integration tests
    └── test_shap.py           # SHAP explainability tests
```

---

## Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.12 |
| **ML Model** | XGBoost |
| **Explainability** | SHAP |
| **Hyperparameter Tuning** | Optuna |
| **API Framework** | FastAPI + Uvicorn |
| **Data Validation** | Pydantic |
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **Testing** | Pytest, HTTPX |
| **Frontend** | HTML, CSS, JavaScript (SPA) |

---

## Model Performance

| Metric | Value |
|---|---|
| RMSE | ~0.128 |
| R² Score | ~0.869 |
| Dataset | Ames Housing (2,919 records) |
| Engineered Features | 40+ |
| Confidence Interval | 10th – 90th percentile |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/mdsa757/HousePricePrediction.git
cd HousePricePrediction
```

### 2. Create and activate virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
# Basic training
python run_training.py

# With hyperparameter tuning (recommended first run)
python run_training.py --tune --trials 50
```

### 5. Start the API server

```bash
python run_server.py
```

Server runs at: `http://localhost:8000`  
API docs at: `http://localhost:8000/docs`  
Web UI at: `http://localhost:8000`

---

## API Reference

### `GET /health`
Returns server and model status.

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### `POST /api/predict`
Submit property features and receive a price prediction.

**Request body (example):**
```json
{
  "GrLivArea": 1800,
  "BedroomAbvGr": 3,
  "FullBath": 2,
  "YearBuilt": 2005,
  "OverallQual": 7,
  "Neighborhood": "CollgCr",
  "GarageCars": 2,
  "TotalBsmtSF": 900
}
```

**Response:**
```json
{
  "predicted_price": 215400.0,
  "lower_bound": 189000.0,
  "upper_bound": 247000.0,
  "shap_explanations": {
    "OverallQual": 0.18,
    "GrLivArea": 0.14,
    "Neighborhood": 0.09,
    "YearBuilt": 0.07
  }
}
```

---

## Data Flow

```
User Input (Frontend / API)
        ↓
Schema Validation  (api/schemas.py)
        ↓
Preprocessing      (pipeline/preprocess.py)
        ↓
XGBoost Prediction (models/house_price_model.pkl)
        ↓
Quantile Bounds    (house_price_lower.pkl + upper.pkl)
        ↓
SHAP Explanations  (explainability/shap_explainer.py)
        ↓
JSON Response → Frontend Display
```

---

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_api.py
pytest tests/test_pipeline.py
pytest tests/test_shap.py
```

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

## Author

**mdsa757** — [GitHub Profile](https://github.com/mdsa757)

Built with curiosity, persistence, and a lot of prompting. 🚀