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
    if r.status_code == 503:
        pytest.skip("Models not trained yet.")
    assert r.status_code == 200
    data = r.json()
    assert data["predicted_price"] > 10_000
    assert data["price_lower"] <= data["predicted_price"]
    assert data["price_upper"] >= data["predicted_price"]
    assert len(data["shap_contributions"]) > 0

def test_predict_empty_body(client):
    """Empty body should still return a prediction using training medians."""
    r = client.post("/api/predict", json={})
    if r.status_code == 503:
        pytest.skip("Models not trained yet.")
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 0

def test_predict_tiny_house(client):
    r = client.post("/api/predict", json={"GrLivArea": 300, "OverallQual": 1})
    if r.status_code == 503:
        pytest.skip("Models not trained yet.")
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 0

def test_predict_luxury_house(client):
    r = client.post("/api/predict", json={"GrLivArea": 5500, "OverallQual": 10})
    if r.status_code == 503:
        pytest.skip("Models not trained yet.")
    assert r.status_code == 200
    assert r.json()["predicted_price"] > 100_000
    assert r.json()["extrapolation_warning"] is not None

def test_confidence_interval_ordering(client):
    r = client.post("/api/predict", json={"GrLivArea": 2000, "OverallQual": 7})
    if r.status_code == 503:
        pytest.skip("Models not trained yet.")
    data = r.json()
    assert data["price_lower"] <= data["predicted_price"] <= data["price_upper"]
