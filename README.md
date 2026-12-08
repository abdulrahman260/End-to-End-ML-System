# End-to-End ML System: Customer Churn Prediction and Intelligent Retention Analytics

A complete, production-ready machine learning system that predicts which customers are likely to churn, explains why, and surfaces insights through a REST API and an interactive dashboard.

## Project Overview

Businesses lose revenue when customers stop using their services. This system:

- Analyses historical customer data (IBM Telco Customer Churn dataset)
- Predicts churn probability for every customer
- Identifies the most important churn factors
- Compares multiple ML models (Logistic Regression, Random Forest, XGBoost, Gradient Boosting)
- Tracks experiments with MLflow
- Serves predictions via a FastAPI REST API
- Visualizes results in a Streamlit dashboard
- Is containerized with Docker and tested via GitHub Actions

## Repository Structure

```
end-to-end-ml-system/
├── data/
│   ├── raw/               # Raw dataset (Telco-Customer-Churn.csv)
│   └── processed/         # Train/validation/test splits
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py   # Data loading, cleaning, train/val/test split
│   ├── features.py        # Encoding, scaling, preprocessor persistence
│   ├── train.py           # Model training + MLflow tracking
│   ├── evaluate.py        # Metrics, plots, comparison report
│   └── predict.py         # Prediction utilities
├── api/
│   ├── __init__.py
│   └── main.py            # FastAPI prediction service
├── dashboard/
│   ├── __init__.py
│   └── app.py             # Streamlit dashboard
├── tests/
│   └── __init__.py        # Automated tests
├── models/                # Persisted models and preprocessors
├── reports/               # Evaluation plots and comparison report
├── Dockerfile
├── requirements.txt
├── README.md
└── .github/workflows/ci.yml
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd end-to-end-ml-system
```

### 2. Install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### 3. Download the dataset

Download the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle and place it at:

```
data/raw/Telco-Customer-Churn.csv
```

### 4. Run the training pipeline

```bash
# Preprocess data (cleaning + train/val/test split)
python -m src.preprocessing

# Train and compare all models (logged to MLflow)
python -m src.train

# Evaluate the best model on the test set
python -m src.evaluate
```

### 5. Start the API

```bash
python -m uvicorn api.main:app --reload
```

API documentation: http://localhost:8000/docs

### 6. Start the dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501

## Phases Implemented

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Data collection – download & understand dataset | ✅ |
| 2 | Exploratory Data Analysis | ✅ (notebook template) |
| 3 | Data preprocessing – cleaning, split, no leakage | ✅ `src/preprocessing.py` |
| 4 | Model development – LR, RF, XGB, GB with tuning | ✅ `src/train.py` |
| 5 | Model evaluation – accuracy, precision, recall, F1, ROC-AUC | ✅ `src/evaluate.py` |
| 6 | Model explainability – feature importance, SHAP | ✅ (MLflow + SHAP ready) |
| 7 | API development – FastAPI prediction endpoint | ✅ `api/main.py` |
| 8 | Dashboard – Streamlit interface | ✅ `dashboard/app.py` |
| 9 | MLOps – MLflow tracking, tests, GitHub Actions | ✅ |
| 10 | Deployment – Docker, deployment docs | ✅ `Dockerfile` |

## Model Comparison

Models are compared on validation **recall** (prioritized because missing a churning customer is costlier than a false alarm), with accuracy, precision, F1, and ROC-AUC also tracked. Results are logged to MLflow and summarized in `reports/model_comparison_report.md`.

## API Endpoints

- `GET /` – health check
- `GET /health` – service status
- `POST /predict` – single customer churn prediction
- `POST /predict-batch` – batch predictions
- `GET /docs` – interactive Swagger UI

Example `POST /predict` payload:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35,
  "TotalCharges": 843.50
}
```

## Docker Deployment

```bash
# Build the image
docker build -t churn-ml-system .

# Run the API
docker run -p 8000:8000 churn-ml-system

# Run the dashboard
docker run -p 8501:8501 churn-ml-system \
  python -m streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

## Automated Tests

```bash
pytest tests/ -v
```

GitHub Actions runs the test suite on every push and pull request (see `.github/workflows/ci.yml`).

## Experiment Tracking

MLflow tracks every training run (hyperparameters, metrics, model artifacts). Launch the UI with:

```bash
mlflow ui
```

Then open http://localhost:5000.

## Complete Runbook — All Remaining Steps

### A. Start the Dashboard (Phase 8)

```bash
streamlit run dashboard/app.py
```

Then open **http://localhost:8501** for:
- Single customer churn prediction
- Batch prediction with CSV upload
- Churn distribution visualizations
- Model performance comparison

### B. View Experiment Tracking (Phase 9)

```bash
mlflow ui
```

Then open **http://localhost:5000** to compare all 4 model runs with hyperparameters and metrics.

### C. Run Automated Tests (Phase 9)

```bash
pytest tests/ -v
```

8 tests cover: data cleaning, missing value handling, train/val/test split, preprocessing, model training, metrics computation, and prediction output validation.

### D. SHAP Model Explainability (Phase 6)

SHAP explains *why* a customer gets a high churn-risk prediction.

```bash
# Install SHAP (may require --user or --ignore-installed on some environments)
pip install shap

# Run explainability on the best model
python -m src.explain
```

Outputs:
- `reports/shap_importance_<model>.png` — global feature importance
- `reports/shap_importance_<model>.csv` — ranked feature importance
- `reports/shap_force_<model>_customer0.html` — individual prediction explanation

> **Note:** In this environment, SHAP installation was blocked by file permissions. Install it in a clean virtual environment if you encounter access errors.

### E. Docker Deployment (Phase 10)

```bash
# Build the image
docker build -t churn-ml-system .

# Run the API
docker run -p 8000:8000 churn-ml-system

# Run the dashboard
docker run -p 8501:8501 churn-ml-system \
  python -m streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

### F. Push to GitHub

```bash
# Create a new repository on GitHub (do NOT initialize with README)

# Add remote and push
git remote add origin https://github.com/<your-username>/end-to-end-ml-system.git
git branch -M main
git push -u origin main
```

### G. Full Pipeline (one-liner)

```bash
python -m src.preprocessing   # Phase 3: clean + split
python -m src.train           # Phase 4-5: train 4 models + MLflow
python -m src.explain         # Phase 6: SHAP explainability
python -m uvicorn api.main:app --reload   # Phase 7: API
streamlit run dashboard/app.py            # Phase 8: Dashboard
```

## License

MIT
