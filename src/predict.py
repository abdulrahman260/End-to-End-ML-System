"""Prediction utilities: load model + preprocessor and predict churn probability."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import transform_data, load_preprocessor

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")


def load_model(model_name: str, models_dir: Path = MODELS_DIR) -> Any:
    """Load a persisted scikit-learn model."""
    model_path = models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    logger.info("Loaded model from %s", model_path)
    return model


def predict_churn_probability(
    model: Any,
    preprocessor: Any,
    input_df: pd.DataFrame,
    numeric: list[str],
    binary: list[str],
) -> np.ndarray:
    """Return churn probability (class 1) for each row in input_df."""
    transformed = transform_data(preprocessor, input_df, numeric, binary)
    probabilities = model.predict_proba(transformed)[:, 1]
    return probabilities


def predict_churn_label(
    model: Any,
    preprocessor: Any,
    input_df: pd.DataFrame,
    numeric: list[str],
    binary: list[str],
    threshold: float = 0.5,
) -> np.ndarray:
    """Return binary churn label (1 = churn) using a probability threshold."""
    probs = predict_churn_probability(model, preprocessor, input_df, numeric, binary)
    return (probs >= threshold).astype(int)
