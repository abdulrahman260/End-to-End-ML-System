"""Model evaluation: metrics, comparison report, and test-set evaluation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")
MODELS_DIR = Path("models")


def compute_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Return a dictionary of classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def evaluate_on_test(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Evaluate a trained model on the held-out test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    logger.info("Test-set metrics: %s", metrics)
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name: str, out_dir: Path = REPORTS_DIR) -> None:
    """Save a confusion-matrix heatmap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path = out_dir / f"confusion_matrix_{model_name}.png"
    plt.savefig(path)
    plt.close()
    logger.info("Saved confusion matrix to %s", path)


def plot_roc_curve(y_true, y_prob, model_name: str, out_dir: Path = REPORTS_DIR) -> None:
    """Save an ROC curve plot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    plt.tight_layout()
    path = out_dir / f"roc_curve_{model_name}.png"
    plt.savefig(path)
    plt.close()
    logger.info("Saved ROC curve to %s", path)


def generate_comparison_report(
    model_metrics: dict[str, dict[str, float]],
    out_path: Path = REPORTS_DIR / "model_comparison_report.md",
) -> None:
    """Write a Markdown comparison report of all models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model Comparison Report",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|-------|----------|-----------|--------|----|---------|",
    ]
    for model, metrics in model_metrics.items():
        lines.append(
            f"| {model} | {metrics['accuracy']:.3f} | {metrics['precision']:.3f} | "
            f"{metrics['recall']:.3f} | {metrics['f1']:.3f} | {metrics['roc_auc']:.3f} |"
        )
    lines += [
        "",
        "## Recommendation",
        "",
        "Prioritize recall (minimizing false negatives) because the cost of "
        "missing a churning customer is higher than the cost of a false alarm.",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote comparison report to %s", out_path)


def save_evaluation_artifacts(
    model: Any,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: Path = REPORTS_DIR,
) -> dict[str, float]:
    """Run full test-set evaluation and save plots + metrics."""
    metrics = evaluate_on_test(model, X_test, y_test)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    plot_confusion_matrix(y_test, y_pred, model_name, out_dir)
    plot_roc_curve(y_test, y_prob, model_name, out_dir)

    metrics_path = out_dir / f"test_metrics_{model_name}.json"
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved test metrics to %s", metrics_path)

    return metrics
