"""SHAP explainability for churn predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.features import get_column_lists, load_preprocessor, transform_data
from src.predict import load_model

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def explain_model(
    model_name: str,
    X_background: pd.DataFrame,
    X_to_explain: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    out_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Generate SHAP explanations for a trained model.

    - Uses a sample of the background data for the explainer.
    - Saves a summary plot (bar) and a force plot for the first customer.
    - Returns a dictionary of mean |SHAP value| per feature (global importance).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load artifacts
    model = load_model(model_name, models_dir)
    preprocessor = load_preprocessor()
    meta = joblib.load(models_dir / "feature_metadata.joblib")
    numeric: list[str] = meta.get("numeric", [])
    binary: list[str] = meta.get("binary", [])

    # Transform data
    X_bg_t = transform_data(preprocessor, X_background, numeric, binary)
    X_exp_t = transform_data(preprocessor, X_to_explain, numeric, binary)

    # SHAP explainer (TreeExplainer for tree models, LinearExplainer otherwise)
    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = shap.LinearExplainer(model, X_bg_t)

    shap_values = explainer.shap_values(X_exp_t)

    # If binary classification, shap_values may be a list; take class 1
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    feature_names = X_exp_t.columns.tolist()

    # --- Global importance: mean |SHAP| per feature ---
    mean_abs_shap = pd.Series(
        np.abs(shap_values).mean(axis=0), index=feature_names
    ).sort_values(ascending=False)

    # Bar plot
    plt.figure(figsize=(10, 6))
    mean_abs_shap.head(15).plot(kind="barh", color="steelblue")
    plt.gca().invert_yaxis()
    plt.title(f"SHAP Feature Importance - {model_name}")
    plt.xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_importance_{model_name}.png", dpi=150)
    plt.close()

    # Force plot for first customer (saved as HTML)
    try:
        shap.initjs()
        force_plot = shap.force_plot(
            explainer.expected_value,
            shap_values[0],
            X_exp_t.iloc[0],
            feature_names=feature_names,
            show=False,
        )
        shap.save_html(out_dir / f"shap_force_{model_name}_customer0.html", force_plot)
    except Exception as exc:  # noqa: BLE001
        print(f"Could not save force plot: {exc}")

    # Save global importance to CSV
    mean_abs_shap.to_csv(out_dir / f"shap_importance_{model_name}.csv")

    return {
        "model": model_name,
        "top_features": mean_abs_shap.head(10).to_dict(),
        "importance_csv": str(out_dir / f"shap_importance_{model_name}.csv"),
        "force_plot_html": str(out_dir / f"shap_force_{model_name}_customer0.html"),
    }


if __name__ == "__main__":
    import pandas as pd

    # Load a small background sample from processed data
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")

    background = X_train.sample(100, random_state=42)
    to_explain = X_test.head(5)

    result = explain_model("logistic_regression", background, to_explain)
    print("SHAP explainability complete:")
    print(result)
