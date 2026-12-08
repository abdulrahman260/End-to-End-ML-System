# Dockerfile for the End-to-End ML Churn Prediction System
#
# Build:  docker build -t churn-ml-system .
# Run API: docker run -p 8000:8000 churn-ml-system api
# Run Dashboard: docker run -p 8501:8501 churn-ml-system dashboard

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY tests ./tests
COPY data ./data
COPY models ./models

# Expose API and dashboard ports
EXPOSE 8000 8501

# Default command: run the API
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
