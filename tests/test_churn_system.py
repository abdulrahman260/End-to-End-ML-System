"""Automated tests for the customer churn ML system."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import load_data, clean_data, split_data, prepare_data
from src.features import fit_preprocessor, transform_data, get_column_lists
from src.train import train_all_models, select_best_model, save_model
from src.evaluate import compute_metrics, evaluate_on_test
from src.predict import predict_churn_probability, predict_churn_label
from src.features import load_preprocessor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A small synthetic Telco-like dataframe for testing."""
    return pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(100)],
        "gender": np.random.choice(["Male", "Female"], 100),
        "SeniorCitizen": np.random.choice([0, 1], 100),
        "Partner": np.random.choice(["Yes", "No"], 100),
        "Dependents": np.random.choice(["Yes", "No"], 100),
        "tenure": np.random.randint(0, 72, 100),
        "PhoneService": np.random.choice(["Yes", "No"], 100),
        "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], 100),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], 100),
        "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], 100),
        "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], 100),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], 100),
        "TechSupport": np.random.choice(["Yes", "No", "No internet service"], 100),
        "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], 100),
        "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], 100),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], 100),
        "PaperlessBilling": np.random.choice(["Yes", "No"], 100),
        "PaymentMethod": np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], 100
        ),
        "MonthlyCharges": np.round(np.random.uniform(20, 120, 100), 2),
        "TotalCharges": np.round(np.random.uniform(0, 5000, 100), 2),
        "Churn": np.random.choice(["Yes", "No"], 100),
    })


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

def test_clean_data_encodes_churn(sample_df):
    cleaned = clean_data(sample_df)
    assert "customerID" not in cleaned.columns
    assert set(cleaned["Churn"].unique()) <= {0, 1}
    assert cleaned["TotalCharges"].dtype in (np.float64, np.int64)


def test_clean_data_fills_missing_totalcharges():
    df = pd.DataFrame({
        "customerID": ["C00001"],
        "gender": ["Male"],
        "SeniorCitizen": [0],
        "Partner": ["No"],
        "Dependents": ["No"],
        "tenure": [0],
        "PhoneService": ["No"],
        "MultipleLines": ["No phone service"],
        "InternetService": ["No"],
        "OnlineSecurity": ["No internet service"],
        "OnlineBackup": ["No internet service"],
        "DeviceProtection": ["No internet service"],
        "TechSupport": ["No internet service"],
        "StreamingTV": ["No internet service"],
        "StreamingMovies": ["No internet service"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["No"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [0.0],
        "TotalCharges": [" "],  # whitespace -> NaN
        "Churn": ["No"],
    })
    cleaned = clean_data(df)
    assert cleaned["TotalCharges"].iloc[0] == 0.0


def test_split_data_produces_three_sets(sample_df):
    cleaned = clean_data(sample_df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(cleaned)
    assert len(X_train) + len(X_val) + len(X_test) == len(cleaned)
    assert set(y_train.unique()) <= {0, 1}
    assert set(y_val.unique()) <= {0, 1}
    assert set(y_test.unique()) <= {0, 1}


# ---------------------------------------------------------------------------
# Feature tests
# ---------------------------------------------------------------------------

def test_fit_and_transform_preprocessor(sample_df):
    cleaned = clean_data(sample_df)
    X_train, X_val, _, y_train, _, _ = split_data(cleaned)
    preprocessor, numeric, binary, categorical = fit_preprocessor(X_train)
    assert preprocessor is not None
    assert len(numeric) > 0
    assert len(binary) > 0

    X_train_t = transform_data(preprocessor, X_train, numeric, binary)
    X_val_t = transform_data(preprocessor, X_val, numeric, binary)
    assert X_train_t.shape[1] == X_val_t.shape[1]
    assert not X_train_t.isnull().any().any()


def test_load_preprocessor(sample_df):
    cleaned = clean_data(sample_df)
    X_train, _, _, _, _, _ = split_data(cleaned)
    fit_preprocessor(X_train)
    preprocessor = load_preprocessor()
    assert preprocessor is not None


# ---------------------------------------------------------------------------
# Training tests
# ---------------------------------------------------------------------------

def test_train_all_models(sample_df):
    cleaned = clean_data(sample_df)
    X_train, X_val, _, y_train, y_val, _ = split_data(cleaned)
    preprocessor, numeric, binary, _ = fit_preprocessor(X_train)
    X_train_t = transform_data(preprocessor, X_train, numeric, binary)
    X_val_t = transform_data(preprocessor, X_val, numeric, binary)

    results = train_all_models(X_train_t, y_train, X_val_t, y_val, tune=False)
    assert len(results) == 4  # LR, RF, XGB, GB
    for model_name, (model, metrics) in results.items():
        assert "accuracy" in metrics
        assert "recall" in metrics
        assert "roc_auc" in metrics

    best_name, best_model, best_metrics = select_best_model(results, metric="recall")
    assert best_name in results
    assert best_model is not None


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

def test_compute_metrics():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    y_prob = np.array([0.1, 0.9, 0.4, 0.2])
    metrics = compute_metrics(y_true, y_pred, y_prob)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


# ---------------------------------------------------------------------------
# Prediction tests
# ---------------------------------------------------------------------------

def test_predict_probability_and_label(sample_df):
    cleaned = clean_data(sample_df)
    X_train, _, _, y_train, _, _ = split_data(cleaned)
    preprocessor, numeric, binary, _ = fit_preprocessor(X_train)
    X_train_t = transform_data(preprocessor, X_train, numeric, binary)

    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_t, y_train)

    sample = X_train.head(3)
    probs = predict_churn_probability(model, preprocessor, sample, numeric, binary)
    labels = predict_churn_label(model, preprocessor, sample, numeric, binary)

    assert len(probs) == 3
    assert len(labels) == 3
    assert all(0 <= p <= 1 for p in probs)
    assert all(l in (0, 1) for l in labels)
