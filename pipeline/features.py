import pandas as pd

REQUIRED_COLS = ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
                 "YrSold", "YearBuilt", "YearRemodAdd",
                 "FullBath", "HalfBath"]

def safe_get(df, col, default=0):
    if col in df.columns:
        return df[col].fillna(default)
    return pd.Series(default, index=df.index)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates derived features. Never mutates input — always works on a copy.
    Must be called before train/test split to avoid data leakage.
    """
    df = df.copy()

    # Total square footage — strongest price driver
    df["TotalSF"] = (
        safe_get(df, "TotalBsmtSF", 0)
        + safe_get(df, "1stFlrSF", 0)
        + safe_get(df, "2ndFlrSF", 0)
    )

    # Age at time of sale — newer = higher price
    df["HouseAge"] = safe_get(df, "YrSold", 2010) - safe_get(df, "YearBuilt", 2000)

    # Years since last remodel
    df["RemodelAge"] = safe_get(df, "YrSold", 2010) - safe_get(df, "YearRemodAdd", 2000)

    # Combined bathroom count (half baths count as 0.5)
    df["TotalBaths"] = (
        safe_get(df, "FullBath", 0)
        + safe_get(df, "HalfBath", 0) * 0.5
    )

    return df

def get_feature_names() -> list[str]:
    """Returns the list of all feature columns (derived + raw) used for training."""
    return [
        "GrLivArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
        "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
        "YrSold", "GarageArea", "TotalSF", "HouseAge",
        "RemodelAge", "TotalBaths",
        "Neighborhood", "BldgType", "HouseStyle", "ExterQual", "KitchenQual"
    ]
