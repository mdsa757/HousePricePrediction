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
