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
│   ├── predict.py         # Prediction utilities
│   └── explain.py         # SHAP model explainability
├── api/
│   ├── __init__.py
│   └── main.py            # FastAPI prediction service
├── dashboard/
│   ├── __init__.py
│   └── app.py             # Streamlit dashboard
├── tests/
│   └── test_churn_system.py  # Automated tests (8 tests)
├── models/                # Persisted models and preprocessors
├── reports/               # Evaluation plots and comparison report
├── mlruns/                # MLflow experiment tracking
├── Dockerfile             # Containerization
├── docker-compose.yml     # Multi-service orchestration
├── .dockerignore          # Docker ignore rules
├── requirements.txt       # Python dependencies
├── README.md
└── .github/workflows/
    ├── ci.yml             # Continuous Integration
    └── deploy.yml         # Continuous Deployment
```

## Getting Started

### Prerequisites

- Python 3.9+
- Docker (optional, for containerized deployment)

### 1. Clone the repository

```bash
git clone https://github.com/abdulrahman260/End-to-End-ML-System.git
cd End-to-End-ML-System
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

# Generate SHAP explanations (optional)
python -m src.explain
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
| 6 | Model explainability – SHAP feature importance | ✅ `src/explain.py` |
| 7 | API development – FastAPI prediction endpoint | ✅ `api/main.py` |
| 8 | Dashboard – Streamlit interface | ✅ `dashboard/app.py` |
| 9 | MLOps – MLflow tracking, tests, GitHub Actions | ✅ |
| 10 | Deployment – Docker, docker-compose, CI/CD | ✅ |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | API info |
| `GET /health` | GET | Service status |
| `POST /predict` | POST | Single customer churn prediction |
| `POST /predict-batch` | POST | Batch predictions |
| `GET /docs` | GET | Interactive Swagger UI |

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

### Option 1: Docker Compose (Recommended for local development)

```bash
# Build and start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop all services
docker-compose down
```

This starts:
- **API**: http://localhost:8000
- **Dashboard**: http://localhost:8501

### Option 2: Docker alone

```bash
# Build the image
docker build -t churn-ml-system .

# Run the API
docker run -p 8000:8000 churn-ml-system

# Run the dashboard
docker run -p 8501:8501 churn-ml-system \
  python -m streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

## GitHub Actions CI/CD

The repository includes two workflows:

### `.github/workflows/ci.yml`
Runs on every push and pull request:
- Installs dependencies
- Runs the test suite (8 tests)

### `.github/workflows/deploy.yml`
Runs on push to `main`:
- Runs tests
- Builds and pushes Docker image to Docker Hub
- Deploys to your server via SSH

### Setting up Deployment

To enable automated deployment, add these secrets to your GitHub repository (Settings → Secrets and variables → Actions):

| Secret | Description | Example |
|--------|-------------|---------|
| `DOCKERHUB_USERNAME` | Your Docker Hub username | `yourusername` |
| `DOCKERHUB_TOKEN` | Your Docker Hub access token | `ghp_xxx...` |
| `SSH_HOST` | Your server IP or hostname | `1.2.3.4` |
| `SSH_USERNAME` | SSH username | `ubuntu` |
| `SSH_KEY` | Your SSH private key | `-----BEGIN OPENSSH PRIVATE KEY-----...` |

## Automated Tests

```bash
pytest tests/ -v
```

8 tests cover: data cleaning, missing value handling, train/val/test split, preprocessing, model training, metrics computation, prediction output validation, and MLflow model logging.

## Experiment Tracking

MLflow tracks every training run (hyperparameters, metrics, model artifacts). Launch the UI with:

```bash
mlflow ui
```

Then open http://localhost:5000.

## License

MIT
