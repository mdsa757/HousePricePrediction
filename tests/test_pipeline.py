import numpy as np
import pytest
from pipeline.ingest import load_data
from pipeline.features import engineer_features
from pipeline.preprocess import preprocess

@pytest.fixture(scope="module")
def data():
    return preprocess(load_data())

def test_load_data():
    df = load_data()
    assert df.shape[0] > 100
    assert "SalePrice" in df.columns

def test_feature_engineering_adds_columns():
    df = load_data()
    df_feat = engineer_features(df)
    for col in ["TotalSF", "HouseAge", "RemodelAge", "TotalBaths"]:
        assert col in df_feat.columns

def test_feature_engineering_no_mutation():
    df = load_data()
    original_cols = list(df.columns)
    engineer_features(df)
    assert list(df.columns) == original_cols

def test_no_data_leakage_in_scaler(data):
    """Test set mean must NOT be ~0 — if it is, scaler was refit on test data."""
    test_mean = np.abs(data["X_test"].mean(axis=0)).mean()
    assert test_mean > 0.01, "Possible data leakage: X_test mean is ~0"

def test_train_test_split_sizes(data):
    total = data["X_train"].shape[0] + data["X_test"].shape[0]
    assert data["X_train"].shape[0] > data["X_test"].shape[0]
    assert data["X_train"].shape[1] == data["X_test"].shape[1]

def test_target_is_log_transformed(data):
    """y values should be in log scale — all < 20 (log(SalePrice) is ~11–13)."""
    assert data["y_train"].max() < 20
    assert data["y_train"].min() > 0
