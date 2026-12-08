"""Streamlit dashboard for customer churn prediction and retention analytics."""

from __future__ import annotations

# NumPy 2.0 compatibility shims for Plotly (np.bool8, np.int0, etc. removed in NumPy 2.0)
import numpy as _np
for _attr, _replacement in [
    ("bool8", "bool_"),
    ("int0", "int_"),
    ("float0", "float_"),
    ("complex0", "complex_"),
    ("object0", "object_"),
]:
    if not hasattr(_np, _attr) and hasattr(_np, _replacement):
        setattr(_np, _attr, getattr(_np, _replacement))

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

API_URL = "http://localhost:8000"
MODELS_DIR = Path("models")


def call_api_predict(payload: dict) -> dict | None:
    """Call the FastAPI /predict endpoint."""
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API error: {resp.status_code} - {resp.text}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not reach the API at {API_URL}: {exc}")
    return None


def load_sample_data() -> pd.DataFrame | None:
    """Load a sample of the raw dataset for the dashboard distribution view."""
    raw_path = Path("data/raw/Telco-Customer-Churn.csv")
    if raw_path.exists():
        return pd.read_csv(raw_path)
    return None


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("Churn Analytics")
page = st.sidebar.radio(
    "Navigate",
    ["Single Prediction", "Batch Prediction", "Churn Distribution", "Model Performance"],
)

# ---------------------------------------------------------------------------
# Page: Single Prediction
# ---------------------------------------------------------------------------
if page == "Single Prediction":
    st.title("🔮 Individual Customer Churn Prediction")
    st.write("Enter customer details to predict churn risk.")

    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, value=12)
        phoneservice = st.selectbox("Phone Service", ["Yes", "No"])

    with col2:
        multiplelines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internetservice = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        onlinesecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        onlinebackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        deviceprotection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        techsupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    with col3:
        streamingtv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streamingmovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        paymentmethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthlycharges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
        totalcharges = st.number_input("Total Charges", min_value=0.0, value=monthlycharges * tenure)

    if st.button("Predict Churn", type="primary"):
        payload = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phoneservice,
            "MultipleLines": multiplelines,
            "InternetService": internetservice,
            "OnlineSecurity": onlinesecurity,
            "OnlineBackup": onlinebackup,
            "DeviceProtection": deviceprotection,
            "TechSupport": techsupport,
            "StreamingTV": streamingtv,
            "StreamingMovies": streamingmovies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": paymentmethod,
            "MonthlyCharges": float(monthlycharges),
            "TotalCharges": float(totalcharges),
        }
        result = call_api_predict(payload)
        if result:
            prob = result["churn_probability"]
            st.metric("Churn Probability", f"{prob:.1%}")
            st.metric("Prediction", "Churn" if result["churn_prediction"] == 1 else "No Churn")
            st.metric("Risk Level", result["risk_level"])

            # Gauge chart
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Churn Risk (%)"},
                    gauge={
                        "axis": {"range": [None, 100]},
                        "bar": {"color": "red" if prob > 0.5 else "green"},
                        "steps": [
                            {"range": [0, 50], "color": "lightgreen"},
                            {"range": [50, 75], "color": "yellow"},
                            {"range": [75, 100], "color": "lightcoral"},
                        ],
                    },
                )
            )
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Page: Batch Prediction
# ---------------------------------------------------------------------------
elif page == "Batch Prediction":
    st.title("📦 Batch Customer Churn Prediction")
    st.write("Upload a CSV file with customer records to get churn predictions for all.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Preview:", df.head())

        if st.button("Run Batch Prediction", type="primary"):
            # Convert to records and call API in chunks
            results = []
            batch = df.to_dict(orient="records")
            # Send as a single batch request
            try:
                resp = requests.post(f"{API_URL}/predict-batch", json=batch, timeout=60)
                if resp.status_code == 200:
                    preds = resp.json()
                    df["churn_probability"] = [p["churn_probability"] for p in preds]
                    df["churn_prediction"] = [p["churn_prediction"] for p in preds]
                    df["risk_level"] = [p["risk_level"] for p in preds]
                    st.write("Predictions:", df.head(20))
                    csv = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Predictions CSV",
                        csv,
                        "churn_predictions.csv",
                        "text/csv",
                    )
                else:
                    st.error(f"API error: {resp.status_code} - {resp.text}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Batch prediction failed: {exc}")

# ---------------------------------------------------------------------------
# Page: Churn Distribution
# ---------------------------------------------------------------------------
elif page == "Churn Distribution":
    st.title("📈 Churn Distribution & Patterns")
    df = load_sample_data()
    if df is None:
        st.warning("Raw dataset not found at data/raw/Telco-Customer-Churn.csv")
    else:
        st.write("Dataset preview:", df.head())
        st.write(f"Total customers: {len(df)}")

        if "Churn" in df.columns:
            churn_counts = df["Churn"].value_counts()
            fig = px.pie(
                values=churn_counts.values,
                names=churn_counts.index,
                title="Churn Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                if "Contract" in df.columns:
                    fig2 = px.histogram(
                        df, x="Contract", color="Churn", barmode="group",
                        title="Churn by Contract Type",
                    )
                    st.plotly_chart(fig2, use_container_width=True)
            with col2:
                if "MonthlyCharges" in df.columns:
                    fig3 = px.box(df, x="Churn", y="MonthlyCharges",
                                  title="Monthly Charges by Churn")
                    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("🏆 Model Performance & Feature Importance")
    st.write("Model comparison metrics and feature importance from training.")

    reports_dir = Path("reports")
    report_path = reports_dir / "model_comparison_report.md"
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.info("No comparison report found. Run training and evaluation first.")

    # Feature importance placeholder (SHAP values would be plotted here)
    st.info("Feature importance and SHAP explanations are generated during training "
            "and logged to MLflow. View them in the MLflow UI.")
