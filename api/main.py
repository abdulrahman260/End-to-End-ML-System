"""FastAPI Prediction Service for customer churn prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.features import get_column_lists, load_preprocessor, transform_data
from src.predict import load_model

app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API for predicting customer churn probability.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = Path("models")
DEFAULT_MODEL_NAME = "random_forest"  # will be overridden on startup

# Globals populated at startup
_model: Any = None
_preprocessor: Any = None
_feature_meta: dict[str, Any] | None = None
_numeric_cols: list[str] = []
_binary_cols: list[str] = []


class CustomerFeatures(BaseModel):
    """Input schema for a single customer prediction."""

    gender: str = Field(..., example="Female")
    SeniorCitizen: int = Field(..., example=0, ge=0, le=1)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., example=12, ge=0)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="DSL")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., example=70.35, ge=0)
    TotalCharges: float = Field(..., example=843.5, ge=0)


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str
    threshold: float


def _risk_level(prob: float, threshold: float = 0.5) -> str:
    if prob >= 0.7:
        return "High"
    if prob >= threshold:
        return "Medium"
    return "Low"


@app.on_event("startup")
def load_artifacts() -> None:
    """Load the best model, preprocessor, and feature metadata at startup."""
    global _model, _preprocessor, _feature_meta, _numeric_cols, _binary_cols

    meta_path = MODELS_DIR / "feature_metadata.joblib"
    if not meta_path.exists():
        raise RuntimeError("Feature metadata not found. Run training first.")

    _feature_meta = joblib.load(meta_path)
    _numeric_cols = _feature_meta.get("numeric", [])
    _binary_cols = _feature_meta.get("binary", [])

    # Pick the best available model; fall back to any persisted model.
    candidate_models = [
        "random_forest",
        "xgboost",
        "logistic_regression",
        "gradient_boosting",
    ]
    model_path = None
    for name in candidate_models:
        p = MODELS_DIR / f"{name}.joblib"
        if p.exists():
            model_path = p
            DEFAULT_MODEL_NAME = name
            break

    if model_path is None:
        raise RuntimeError("No trained model found in models/. Run training first.")

    _model = load_model(DEFAULT_MODEL_NAME, MODELS_DIR)
    _preprocessor = load_preprocessor()
    print(f"Startup complete: loaded model '{DEFAULT_MODEL_NAME}'")


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Customer Churn Prediction API is running"}


@app.get("/health")
def health() -> dict[str, str]:
    status = "ok" if _model is not None and _preprocessor is not None else "error"
    return {"status": status, "model": DEFAULT_MODEL_NAME}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability for a single customer."""
    if _model is None or _preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_df = pd.DataFrame([customer.model_dump()])

    try:
        from src.predict import predict_churn_probability, predict_churn_label

        prob = float(
            predict_churn_probability(
                _model,
                _preprocessor,
                input_df,
                _numeric_cols,
                _binary_cols,
            )[0]
        )
        label = int(
            predict_churn_label(
                _model,
                _preprocessor,
                input_df,
                _numeric_cols,
                _binary_cols,
                threshold=0.5,
            )[0]
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))

    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=label,
        risk_level=_risk_level(prob),
        threshold=0.5,
    )


@app.post("/predict-batch")
def predict_batch(customers: list[CustomerFeatures]) -> list[PredictionResponse]:
    """Predict churn for multiple customers at once."""
    if _model is None or _preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_df = pd.DataFrame([c.model_dump() for c in customers])

    from src.predict import predict_churn_probability, predict_churn_label

    probs = predict_churn_probability(
        _model, _preprocessor, input_df, _numeric_cols, _binary_cols
    )
    labels = predict_churn_label(
        _model, _preprocessor, input_df, _numeric_cols, _binary_cols, threshold=0.5
    )

    return [
        PredictionResponse(
            churn_probability=round(float(p), 4),
            churn_prediction=int(l),
            risk_level=_risk_level(float(p)),
            threshold=0.5,
        )
        for p, l in zip(probs, labels)
    ]
