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

## License

MIT
