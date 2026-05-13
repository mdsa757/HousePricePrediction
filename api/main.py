from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from api.routes import health, predict
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="House Price Prediction API",
    description="XGBoost-powered property valuation with SHAP explainability",
    version="2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Register API routes
app.include_router(health.router)
app.include_router(predict.router)

# Serve the frontend index.html at root
@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse("frontend/index.html")
