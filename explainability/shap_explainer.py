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
