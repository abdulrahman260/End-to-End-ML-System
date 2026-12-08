"""Feature engineering: encoding categoricals and scaling numerical features."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

# Numerical columns that should be scaled (tree models don't strictly need it,
# but Logistic Regression benefits).
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Binary columns encoded as Yes/No -> map to 1/0.
BINARY_COLUMNS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]


def get_column_lists(df: pd.DataFrame) -> Tuple[list[str], list[str], list[str]]:
    """Return (numeric_cols, binary_cols, categorical_cols) present in df."""
    numeric = [c for c in NUMERIC_COLUMNS if c in df.columns]
    binary = [c for c in BINARY_COLUMNS if c in df.columns]
    categorical = [
        c
        for c in df.columns
        if c not in numeric + binary and pd.api.types.is_string_dtype(df[c])
    ]
    return numeric, binary, categorical


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer that encodes and scales features.

    - Numeric: StandardScaler
    - Binary (Yes/No): mapped to 1/0 via a simple mapping (handled in transform)
    - Categorical: OneHotEncoder (handle_unknown='ignore' for API robustness)
    """
    numeric, binary, categorical = get_column_lists(df)

    transformers = []
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="passthrough")
    return preprocessor, numeric, binary, categorical


def fit_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, list[str], list[str], list[str]]:
    """Fit the preprocessor on the training dataframe and persist it to disk."""
    preprocessor, numeric, binary, categorical = build_preprocessor(df)
    preprocessor.fit(df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info("Fitted preprocessor and saved to %s", PREPROCESSOR_PATH)

    # Save column metadata for the API
    meta = {
        "numeric": numeric,
        "binary": binary,
        "categorical": categorical,
        "feature_names_in": list(df.columns),
    }
    joblib.dump(meta, MODELS_DIR / "feature_metadata.joblib")
    logger.info("Saved feature metadata to %s", MODELS_DIR / "feature_metadata.joblib")

    return preprocessor, numeric, binary, categorical


def transform_data(
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
    numeric: list[str],
    binary: list[str],
) -> pd.DataFrame:
    """Transform a dataframe using the fitted preprocessor.

    Binary columns are mapped Yes/No -> 1/0 before transformation so the
    ColumnTransformer (which only sees them via passthrough) outputs clean values.
    """
    df = df.copy()
    for col in binary:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    transformed = preprocessor.transform(df)

    # Reconstruct feature names
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(transformed.shape[1])]

    return pd.DataFrame(transformed, columns=feature_names, index=df.index)


def load_preprocessor() -> ColumnTransformer:
    """Load the persisted preprocessor from disk."""
    return joblib.load(PREPROCESSOR_PATH)
