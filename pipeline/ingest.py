import pandas as pd
import logging

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["SalePrice", "GrLivArea", "OverallQual", "YearBuilt"]

def load_data(csv_path: str = "data/raw/housing.csv") -> pd.DataFrame:
    """
    Load the housing CSV. Validates required columns are present.
    Returns raw, unmodified DataFrame.
    Raises: FileNotFoundError if CSV not found.
             ValueError if required columns are missing.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    logger.info(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns from {csv_path}")
    return df
