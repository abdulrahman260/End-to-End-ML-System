"""Data preprocessing: loading, cleaning, and splitting the churn dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

TARGET_COLUMN = "Churn"
RAW_DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
PROCESSED_DIR = Path("data/processed")


def load_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco churn dataset from CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    logger.info("Loaded dataset with shape %s from %s", df.shape, path)
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print basic dataset information (columns, dtypes, missing values, duplicates)."""
    logger.info("Dataset shape: %s", df.shape)
    logger.info("Columns:\n%s", df.dtypes.to_string())
    logger.info("Missing values per column:\n%s", df.isnull().sum().to_string())
    logger.info("Duplicate rows: %d", int(df.duplicated().sum()))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and duplicates in the raw dataset.

    - The 'TotalCharges' column contains whitespace strings that become NaN when
      coerced to numeric; these are filled with 0.0 (customers with no tenure).
    - Duplicate rows are removed.
    - The target 'Churn' is encoded from 'Yes'/'No' to 1/0.
    """
    df = df.copy()

    # TotalCharges is stored as object with blank strings -> coerce to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        missing_totalcharges = df["TotalCharges"].isnull().sum()
        if missing_totalcharges > 0:
            logger.info("Filling %d missing TotalCharges values with 0.0", missing_totalcharges)
            df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Encode target variable from Yes/No to 1/0
    if "Churn" in df.columns and pd.api.types.is_string_dtype(df["Churn"]):
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
        logger.info("Encoded Churn target: Yes->1, No->0")

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        logger.info("Removed %d duplicate rows", removed)

    # CustomerID is an identifier, not a feature
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    logger.info("Cleaned dataset shape: %s", df.shape)
    return df


def split_data(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.2,
    val_size: float = 0.125,  # 0.125 of remaining 0.8 = 10% of total
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split into train / validation / test sets without leakage.

    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # First split: train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Second split: train vs val (from the trainval portion)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_size,
        stratify=y_trainval,
        random_state=random_state,
    )

    logger.info(
        "Split sizes -> train: %s, val: %s, test: %s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_processed(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    out_dir: str | Path = PROCESSED_DIR,
) -> None:
    """Save processed splits to CSV files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(out_dir / "X_train.csv", index=False)
    X_val.to_csv(out_dir / "X_val.csv", index=False)
    X_test.to_csv(out_dir / "X_test.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    y_val.to_csv(out_dir / "y_val.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)

    logger.info("Saved processed splits to %s", out_dir)


def prepare_data(
    raw_path: str | Path = RAW_DATA_PATH,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """End-to-end preprocessing: load, clean, split, and optionally save."""
    df = load_data(raw_path)
    inspect_data(df)
    df = clean_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    if save:
        save_processed(X_train, X_val, X_test, y_train, y_val, y_test)
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    prepare_data()
