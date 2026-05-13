# House Price Prediction — V2

## Overview
This is the second version of the House Price Prediction pipeline. V2 introduces a completely usable artifact:
- **API**: A real FastAPI backend (`/api/predict` route)
- **UI**: A single-page application at `index.html` mimicking a real valuation calculator
- **Explainability**: Every prediction returns top SHAP value contributions locally
- **Confidence Intervals**: 10th to 90th percentile predictions with upper/lower bounds.
- **Tuning**: Hyperparameter search via Optuna for maximum model capability.

## V1 Results
Primary models use XGBoost. On the Ames Housing dataset, V1 baseline produced:
- Test RMSE: 0.12853
- R²: 0.8689

## Setup Instructions

1. **Clone the repository** (if you haven't already):
   ```bash
   git clone <repo-url> house-price-v2
   cd house-price-v2
   ```

2. **Create virtual environment and install dependencies**:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
   
3. **Download or provide dataset**:
   Place the dataset at `data/raw/housing.csv`

4. **Train and Tune**:
   ```bash
   # (Optional) Run Optuna hyperparameter search
   python run_training.py --tune --trials 50
   
   # Run full pipeline to train model and quantiles
   python run_training.py
   ```

5. **Start server**:
   ```bash
   python run_server.py
   ```

## API Reference
**Endpoint**: `POST /api/predict`
Accepts a JSON payload containing properties like `GrLivArea`, `OverallQual`, and more.
Returning:
- `predicted_price`: Dollar amount
- `price_lower` & `price_upper`: Quantile bounds
- `confidence_interval`: String representation
- `shap_contributions`: Array of the top 10 features indicating what raised or lowered the price relative to baseline.

**Endpoint**: `GET /api/health`
Returns system status.

## How Confidence Intervals Work
Two extra XGBoost regressors are trained over a quantile objective `reg:quantileerror`.
The `price_lower` bounds property captures `q=0.10` and `price_upper` bounds `q=0.90`. This represents an 80% confident range.

## How SHAP Works
Using the SHAP (SHapley Additive exPlanations) library and a native `TreeExplainer`, each request isolates the marginal value each feature mathematically added or subtracted from the prediction versus the base. Features with positive SHAP mean increased price compared to an average home; negative means decreased.

## Project Structure
```
house-price-v2/
├── data/
│   └── raw/
│       └── housing.csv
├── pipeline/
│   ├── ingest.py
│   ├── features.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── runner.py
├── tuning/
│   └── tune.py
├── explainability/
│   └── shap_explainer.py
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── routes/
│       ├── health.py
│       └── predict.py
├── frontend/
│   └── index.html
├── models/
├── outputs/
├── tests/
├── run_training.py
├── run_server.py
└── README_V2.md
```
