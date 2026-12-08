"""Model training: train and compare multiple classifiers with MLflow tracking."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
MLFLOW_EXPERIMENT = "customer-churn-prediction"

# Default hyperparameter grids for tuning.
PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "solver": ["lbfgs", "liblinear"],
        "max_iter": [1000],
    },
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    },
    "xgboost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6, 10],
        "learning_rate": [0.01, 0.1],
        "subsample": [0.8, 1.0],
    },
    "gradient_boosting": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.01, 0.1],
    },
}

MODEL_BUILDERS: Dict[str, Any] = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}


def setup_mlflow(experiment_name: str = MLFLOW_EXPERIMENT) -> None:
    """Initialize MLflow experiment tracking."""
    mlflow.set_experiment(experiment_name)
    logger.info("MLflow experiment set to '%s'", experiment_name)


def evaluate_model(y_true, y_pred, y_prob) -> Dict[str, float]:
    """Compute standard classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_and_tune(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    tune: bool = True,
    random_state: int = 42,
) -> tuple[Any, Dict[str, float]]:
    """Train a single model, optionally tune hyperparameters, and log to MLflow.

    Returns the fitted model and its validation metrics.
    """
    builder = MODEL_BUILDERS[model_name]
    base_model = builder(random_state=random_state)

    # XGBoost specific: use log_loss for binary classification
    if model_name == "xgboost":
        base_model = builder(
            random_state=random_state,
            eval_metric="logloss",
        )

    if tune and model_name in PARAM_GRIDS:
        logger.info("Tuning hyperparameters for %s ...", model_name)
        search = GridSearchCV(
            base_model,
            PARAM_GRIDS[model_name],
            cv=3,
            scoring="roc_auc",
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        logger.info("Best params for %s: %s", model_name, search.best_params_)
    else:
        model = base_model
        model.fit(X_train, y_train)

    # Validation predictions
    y_val_pred = model.predict(X_val)
    y_val_prob = model.predict_proba(X_val)[:, 1]
    metrics = evaluate_model(y_val, y_val_pred, y_val_prob)

    # MLflow logging
    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model", model_name)
        if tune and model_name in PARAM_GRIDS:
            try:
                mlflow.log_params(model.get_params())
            except Exception:
                pass
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, value)
        # MLflow 3.x requires skops_trusted_types for tree-based models
        try:
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree",
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier",
                ],
            )
        except TypeError:
            mlflow.sklearn.log_model(model, artifact_path="model")

    logger.info("%s validation metrics: %s", model_name, metrics)
    return model, metrics


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    tune: bool = True,
) -> Dict[str, tuple[Any, Dict[str, float]]]:
    """Train and compare all models. Returns a dict of model_name -> (model, metrics)."""
    setup_mlflow()
    results: Dict[str, tuple[Any, Dict[str, float]]] = {}

    for model_name in MODEL_BUILDERS:
        try:
            model, metrics = train_and_tune(
                model_name, X_train, y_train, X_val, y_val, tune=tune
            )
            results[model_name] = (model, metrics)
        except Exception as exc:
            logger.exception("Failed to train %s: %s", model_name, exc)

    return results


def select_best_model(
    results: Dict[str, tuple[Any, Dict[str, float]]],
    metric: str = "recall",
) -> tuple[str, Any, Dict[str, float]]:
    """Select the best model by a given validation metric (default: recall)."""
    best_name = max(results, key=lambda k: results[k][1][metric])
    best_model, best_metrics = results[best_name]
    logger.info("Best model by %s: %s (%s)", metric, best_name, best_metrics)
    return best_name, best_model, best_metrics


def save_model(model: Any, model_name: str, path: str | Path = MODELS_DIR) -> Path:
    """Persist the best model to disk."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model_path = path / f"{model_name}.joblib"
    joblib.dump(model, model_path)
    logger.info("Saved best model to %s", model_path)
    return model_path


if __name__ == "__main__":
    # Example usage: train all models on preprocessed data
    from src.preprocessing import prepare_data
    from src.features import fit_preprocessor, transform_data

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()
    preprocessor, numeric, binary, categorical = fit_preprocessor(X_train)
    X_train_t = transform_data(preprocessor, X_train, numeric, binary)
    X_val_t = transform_data(preprocessor, X_val, numeric, binary)
    X_test_t = transform_data(preprocessor, X_test, numeric, binary)

    results = train_all_models(X_train_t, y_train, X_val_t, y_val, tune=True)
    if results:
        best_name, best_model, best_metrics = select_best_model(results, metric="recall")
        save_model(best_model, best_name)
        print(f"Best model: {best_name} -> {best_metrics}")
    else:
        print("No models trained successfully.")
