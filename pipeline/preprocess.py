import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pipeline.ingest import load_data
from pipeline.features import engineer_features

NUMERIC_FEATURES = [
    "GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
    "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "YrSold", "GarageArea", "TotalSF", "HouseAge", "RemodelAge", "TotalBaths"
]

CATEGORICAL_FEATURES = [
    "Neighborhood", "BldgType", "HouseStyle", "ExterQual", "KitchenQual"
]

TARGET_COL = "SalePrice"


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    """
    Full preprocessing pipeline.

    Returns dict with keys:
        X_train, X_test  — np.ndarray (scaled)
        y_train, y_test  — np.ndarray (log-transformed)
        scaler           — fitted StandardScaler
        feature_names    — list[str] column order after encoding
    """
    df = engineer_features(df.copy())

    # --- Keep only known feature columns + target ---
    keep_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]
    available_cols = [c for c in keep_cols if c in df.columns]
    df = df[available_cols].copy()

    # --- Impute: numeric → median, categorical → mode ---
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # --- Target: log-transform ---
    y = np.log1p(df[TARGET_COL].values)
    df = df.drop(columns=[TARGET_COL])

    # --- One-hot encode categoricals ---
    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=False)
    feature_names = df.columns.tolist()

    X = df.values.astype(np.float64)

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # --- Scale: fit on train ONLY ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)          # NEVER fit_transform here

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
    }


def build_inference_input(
    input_dict: dict,
    feature_names: list[str],
    scaler: StandardScaler
) -> np.ndarray:
    """
    Converts a raw input dict from the API into a scaled numpy array
    ready for model.predict().

    - Missing numeric keys default to 0
    - Feature order matches training order (reindex by feature_names)
    """
    # Engineer features on the single-row DataFrame
    df = pd.DataFrame([input_dict])
    df = engineer_features(df)

    # One-hot encode categoricals
    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=False)

    # Reindex to match training columns exactly — fills missing with 0
    df = df.reindex(columns=feature_names, fill_value=0)

    X = df.values.astype(np.float64)
    return scaler.transform(X)
