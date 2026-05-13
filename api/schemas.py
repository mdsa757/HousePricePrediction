from pydantic import BaseModel, Field
from typing import Optional


class PropertyInput(BaseModel):
    """Raw property features as entered by the user. All fields optional — missing values use training medians."""

    GrLivArea: Optional[float] = Field(None, description="Above-grade living area (sq ft)", ge=0)
    TotalBsmtSF: Optional[float] = Field(None, description="Total basement area (sq ft)", ge=0)
    FirstFlrSF: Optional[float] = Field(None, alias="1stFlrSF", description="First floor sq ft", ge=0)
    SecondFlrSF: Optional[float] = Field(None, alias="2ndFlrSF", description="Second floor sq ft", ge=0)
    OverallQual: Optional[int] = Field(None, description="Overall quality (1–10)", ge=1, le=10)
    OverallCond: Optional[int] = Field(None, description="Overall condition (1–10)", ge=1, le=10)
    YearBuilt: Optional[int] = Field(None, description="Year built", ge=1800, le=2030)
    YearRemodAdd: Optional[int] = Field(None, description="Year remodelled", ge=1800, le=2030)
    YrSold: Optional[int] = Field(None, description="Year sold", ge=1990, le=2030)
    GarageArea: Optional[float] = Field(None, description="Garage area (sq ft)", ge=0)
    FullBath: Optional[int] = Field(None, description="Full bathrooms above grade", ge=0)
    HalfBath: Optional[int] = Field(None, description="Half bathrooms above grade", ge=0)
    Neighborhood: Optional[str] = Field(None, description="Neighborhood")
    BldgType: Optional[str] = Field(None, description="Building type")
    HouseStyle: Optional[str] = Field(None, description="House style")
    ExterQual: Optional[str] = Field(None, description="Exterior quality (Ex/Gd/TA/Fa/Po)")
    KitchenQual: Optional[str] = Field(None, description="Kitchen quality (Ex/Gd/TA/Fa/Po)")

    model_config = {"populate_by_name": True}


class SHAPContribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Point estimate in dollars")
    price_lower: float = Field(..., description="10th percentile estimate in dollars")
    price_upper: float = Field(..., description="90th percentile estimate in dollars")
    confidence_interval: str = Field(..., description="Human-readable interval string")
    shap_contributions: list[SHAPContribution] = Field(..., description="Top 10 SHAP features")
    extrapolation_warning: Optional[str] = Field(None, description="Warning if input is outside training range")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "2.0"
