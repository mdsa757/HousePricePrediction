import os
from fastapi import APIRouter
from api.schemas import HealthResponse

router = APIRouter()
MODEL_PATH = "models/house_price_model.pkl"


@router.get("/api/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=os.path.exists(MODEL_PATH),
    )
