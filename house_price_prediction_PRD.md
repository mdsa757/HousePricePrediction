# Product Requirements Document
## House Price Prediction Model — V1

**Document Version:** 1.0
**Role:** Senior Product Manager
**Status:** Draft — Ready for Review
**Last Updated:** April 2026

---

## 1. Problem Statement

Estimating the market price of a residential property is opaque, inconsistent, and typically requires either expensive professional appraisals or unreliable gut-feel guesses. Buyers, sellers, and real estate students lack an accessible, data-driven tool that can provide an instant, explainable price estimate based on a property's measurable attributes.

This project solves that by building a supervised ML regression model that takes structured property features as input and outputs a predicted sale price — with transparency into which features drive the prediction.

---

## 2. Target User

| User Type | Description |
|---|---|
| **Primary** | Computer science / data science students building their ML portfolio |
| **Secondary** | Junior data scientists who want a reference implementation of an end-to-end regression pipeline |
| **Evaluator** | Hiring managers and technical interviewers reviewing the project on GitHub |

> **V1 is not a consumer product.** It is a well-documented, reproducible ML project that demonstrates core data science competencies. The "user" interacting with it is primarily a developer or evaluator running the notebook or script.

---

## 3. Goals

- Build a working regression model that predicts house prices with measurable accuracy (RMSE, R²)
- Demonstrate a clean, reproducible ML pipeline: data → preprocessing → model → evaluation
- Document model behaviour, edge cases, and feature importance clearly
- Produce a project artefact that is GitHub-ready and interview-presentable

---

## 4. Non-Goals (V1)

- No web UI, API, or frontend of any kind
- No real-time or live data fetching (no Zillow/MLS integration)
- No user authentication or multi-user support
- No deployment to cloud infrastructure (AWS, GCP, Heroku, etc.)
- No automated retraining or model monitoring pipeline
- No support for non-residential property types (commercial, land, etc.)
- No mobile application

---

## 5. Core User Flows

### Flow 1 — Run the Full Pipeline (Primary Flow)

```
Clone repo
    ↓
Open Jupyter Notebook
    ↓
Run all cells top to bottom
    ↓
Dataset loads automatically (sklearn / CSV)
    ↓
EDA visualisations render inline
    ↓
Preprocessing pipeline executes
    ↓
Multiple models train and evaluate
    ↓
Best model selected, metrics printed
    ↓
Feature importance chart renders
    ↓
Saved model file (.pkl) written to disk
```

### Flow 2 — Predict a Single Property Price

```
Load saved model (house_price_model.pkl)
    ↓
Call predict_price(input_dict) with property attributes
    ↓
Receive predicted price in dollars (log-transform reversed)
```

### Flow 3 — Evaluator Reviews the Project

```
Open GitHub repository
    ↓
Read README.md (problem, approach, metrics, how to run)
    ↓
Browse notebook to review code quality and documentation
    ↓
Check model comparison table for iterative improvement evidence
    ↓
Review edge case outputs and feature importance section
```

---

## 6. Feature List

### MVP Features (V1 — Must Have)

| # | Feature | Description |
|---|---|---|
| F1 | **Dataset Loading** | Load California Housing or Kaggle House Prices dataset; no manual setup required |
| F2 | **Exploratory Data Analysis** | Distribution plots, correlation heatmap, missing value summary — all inline in notebook |
| F3 | **Data Preprocessing** | Handle missing values, encode categoricals, remove outliers, log-transform target variable |
| F4 | **Feature Engineering** | Create at minimum 2 derived features (e.g. TotalSF, HouseAge) |
| F5 | **Train/Test Split** | 80/20 stratified split with fixed random seed for reproducibility |
| F6 | **Feature Scaling** | StandardScaler applied correctly — fit on train, transform on test only |
| F7 | **Baseline Model** | Linear Regression as the starting benchmark |
| F8 | **Improved Models** | Ridge, Lasso, Random Forest, and Gradient Boosting trained and evaluated |
| F9 | **Evaluation Metrics** | RMSE and R² reported for every model on the test set |
| F10 | **Cross-Validation** | 5-fold CV scores reported to detect overfitting |
| F11 | **Model Comparison Table** | Side-by-side table of all models with metrics — shows iterative improvement |
| F12 | **sklearn Pipeline** | Preprocessing + best model wrapped in a single Pipeline object |
| F13 | **Model Persistence** | Save/load pipeline using joblib (.pkl file) |
| F14 | **Predict Function** | `predict_price(input_dict)` returns a dollar-value prediction from raw input |
| F15 | **Feature Importance Chart** | Horizontal bar chart of top 15 features driving predictions |
| F16 | **Actual vs Predicted Plot** | Scatter plot showing model accuracy visually |
| F17 | **Edge Case Tests** | At least 5 documented edge case inputs with observed outputs |
| F18 | **README.md** | Project summary, dataset info, model choice rationale, metrics, how to run |

### Future Features (V2 — Post-MVP)

| # | Feature | Description |
|---|---|---|
| V2-F1 | **FastAPI endpoint** | Wrap predict function in a REST API (`POST /predict`) |
| V2-F2 | **Simple web form** | Minimal HTML form to enter property details and see predicted price |
| V2-F3 | **SHAP explainability** | Per-prediction feature contribution using SHAP values |
| V2-F4 | **Hyperparameter tuning** | GridSearchCV / Optuna automated tuning with logged results |
| V2-F5 | **Confidence interval** | Return a price range (±X%) alongside the point estimate |
| V2-F6 | **Docker container** | Dockerfile for fully reproducible environment |
| V2-F7 | **CI/CD pipeline** | GitHub Actions to run tests on every push |

---

## 7. Edge Cases

| Edge Case | Input Scenario | Expected Behaviour |
|---|---|---|
| **Tiny property** | GrLivArea = 200 sqft, OverallQual = 1 | Model returns a low but non-negative price; log-transform prevents negative outputs |
| **Luxury property** | GrLivArea = 8000 sqft, OverallQual = 10 | Model returns a high price; note if it exceeds training data range (extrapolation warning) |
| **Missing feature value** | One field left as NaN in input dict | Preprocessing pipeline fills with training-set median; prediction still completes |
| **New build** | YearBuilt = current year | HouseAge feature = 0; model handles gracefully |
| **Very old property** | YearBuilt = 1900, YrSold = 2010 | HouseAge = 110; model should not break; may have high uncertainty |
| **Zero garage / basement** | GarageArea = 0, TotalBsmtSF = 0 | Valid inputs; model trained on similar examples; returns reasonable price |
| **Outlier combination** | All features at maximum values simultaneously | Model returns high price; document that this input is outside normal training distribution |

---

## 8. Technical Constraints

- **Language:** Python 3.10+
- **Core libraries:** pandas, NumPy, scikit-learn, Matplotlib, Seaborn
- **No paid APIs or services** — fully runnable offline
- **Notebook format:** Jupyter (.ipynb) as primary deliverable
- **Reproducibility:** All random seeds fixed (`random_state=42`)
- **Dataset size:** Must run on a standard laptop in under 2 minutes end-to-end

---

## 9. Success Metrics

| Metric | Target (V1) |
|---|---|
| **Test RMSE** (on log-transformed price) | < 0.15 |
| **Test R²** | > 0.85 |
| **Cross-validation RMSE std deviation** | < 0.02 (low variance = stable model) |
| **Model iterations documented** | At least 4 distinct models compared |
| **Edge cases documented** | At least 5 cases with observed outputs |
| **GitHub README completeness** | Problem + dataset + metrics + run instructions all present |
| **Code reproducibility** | Fresh `git clone` + `pip install -r requirements.txt` → notebook runs top-to-bottom with no errors |

---

## 10. Milestones & Timeline

| Phase | Deliverable | Target |
|---|---|---|
| Phase 1 | Environment set up, dataset loading confirmed | Day 1 |
| Phase 2 | EDA complete, key findings documented | Day 3 |
| Phase 3 | Preprocessing pipeline finalised | Day 6 |
| Phase 4 | All models trained, comparison table complete | Day 10 |
| Phase 5 | sklearn Pipeline built and saved | Day 12 |
| Phase 6 | Edge cases tested, README written, pushed to GitHub | Day 14 |

---

## 11. Out of Scope Clarifications

This document does not cover model fairness auditing, geographic bias in training data, or any regulatory compliance related to automated property valuation (e.g. Fair Housing Act considerations). These are relevant for any production valuation tool but are explicitly deferred beyond V1.

---

*End of Document*
