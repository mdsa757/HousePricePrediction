import numpy as np
import pytest

def test_shap_returns_correct_structure():
    try:
        from pipeline.train import load_model_bundle
        bundle = load_model_bundle()
    except FileNotFoundError:
        pytest.skip("Models not trained yet.")

    from pipeline.ingest import load_data
    from pipeline.preprocess import preprocess, build_inference_input
    from explainability.shap_explainer import explain_prediction

    data = preprocess(load_data())
    X = data["X_test"][:1]
    contributions = explain_prediction(bundle["model"], X, data["feature_names"], top_n=10)

    assert len(contributions) == 10
    for item in contributions:
        assert "feature" in item
        assert "shap_value" in item
        assert isinstance(item["shap_value"], float)

def test_shap_sorted_by_importance():
    try:
        from pipeline.train import load_model_bundle
        bundle = load_model_bundle()
    except FileNotFoundError:
        pytest.skip("Models not trained yet.")

    from pipeline.ingest import load_data
    from pipeline.preprocess import preprocess
    from explainability.shap_explainer import explain_prediction

    data = preprocess(load_data())
    X = data["X_test"][:1]
    contributions = explain_prediction(bundle["model"], X, data["feature_names"])

    abs_values = [abs(c["shap_value"]) for c in contributions]
    assert abs_values == sorted(abs_values, reverse=True)
