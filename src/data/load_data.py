import logging
import os
import sys
from pathlib import Path
import pandas as pd
import requests

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.utils.config import (
    DATASET_URL,
    RAW_DATA_FILE,
    RAW_DATA_DIR,
    TARGET_COL,
    ID_COL,
    EXPECTED_NUMERICAL_COLS,
    EXPECTED_CATEGORICAL_COLS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def download_raw_data(url: str = DATASET_URL, save_path: Path = RAW_DATA_FILE) -> Path:
    """
    Downloads the raw IBM Telco Customer Churn dataset if it doesn't already exist locally.
    
    Args:
        url: Direct HTTP URL to raw dataset CSV.
        save_path: Local pathlib.Path where CSV should be saved.
        
    Returns:
        Path to local raw dataset file.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if save_path.exists():
        logger.info(f"Raw data file already exists at: {save_path}")
        return save_path

    logger.info(f"Downloading raw dataset from {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        logger.info(f"Dataset successfully downloaded and saved to {save_path}")
    except Exception as e:
        logger.error(f"Failed to download dataset from {url}. Error: {e}")
        raise e

    return save_path


def validate_raw_schema(df: pd.DataFrame) -> bool:
    """
    Validates that the raw dataframe contains all required columns and expected attributes.
    
    Args:
        df: Input raw DataFrame.
        
    Returns:
        True if schema is valid, raises ValueError otherwise.
    """
    all_expected = set([ID_COL, TARGET_COL] + EXPECTED_NUMERICAL_COLS + EXPECTED_CATEGORICAL_COLS)
    actual_cols = set(df.columns)
    
    missing_cols = all_expected - actual_cols
    if missing_cols:
        raise ValueError(f"Schema validation failed! Missing expected columns: {missing_cols}")
    
    logger.info("Schema validation passed successfully. All 21 required columns are present.")
    return True


def load_raw_data(filepath: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """
    Loads raw CSV data, executes validation checks, and returns DataFrame.
    
    Args:
        filepath: Path to raw dataset CSV file.
        
    Returns:
        pd.DataFrame containing raw customer churn dataset.
    """
    if not filepath.exists():
        logger.info("File not found locally. Initiating download...")
        download_raw_data(save_path=filepath)

    logger.info(f"Loading raw data from {filepath}...")
    df = pd.read_csv(filepath)
    
    validate_raw_schema(df)
    
    logger.info(f"Dataset loaded with shape: {df.shape} (Rows: {df.shape[0]}, Columns: {df.shape[1]})")
    return df


def inspect_dataset_health(df: pd.DataFrame) -> dict:
    """
    Performs comprehensive diagnostic checks on raw dataset health.
    
    Args:
        df: Input DataFrame.
        
    Returns:
        Dictionary containing dataset summary statistics and diagnostic metrics.
    """
    total_rows, total_cols = df.shape
    duplicates = int(df.duplicated().sum())
    missing_values = df.isnull().sum().to_dict()
    
    # Check for empty spaces in numeric strings (common issue in TotalCharges)
    blank_space_counts = {}
    for col in df.columns:
        if df[col].dtype == 'object':
            blanks = (df[col].astype(str).str.strip() == '').sum()
            if blanks > 0:
                blank_space_counts[col] = int(blanks)

    target_counts = df[TARGET_COL].value_counts().to_dict()
    churn_rate = float((df[TARGET_COL] == 'Yes').mean() * 100)

    summary = {
        "shape": (total_rows, total_cols),
        "duplicate_rows": duplicates,
        "explicit_nulls": missing_values,
        "blank_string_values": blank_space_counts,
        "target_distribution": target_counts,
        "churn_rate_percent": round(churn_rate, 2)
    }
    
    return summary


if __name__ == "__main__":
    logger.info("--- Initiating Phase 1: Data Acquisition & Validation ---")
    raw_path = download_raw_data()
    df_raw = load_raw_data(raw_path)
    health = inspect_dataset_health(df_raw)
    
    print("\n" + "="*50)
    print("      DATASET DIAGNOSTIC & HEALTH SUMMARY")
    print("="*50)
    print(f"Total Customer Records (Rows) : {health['shape'][0]}")
    print(f"Total Features (Columns)      : {health['shape'][1]}")
    print(f"Duplicate Rows                : {health['duplicate_rows']}")
    print(f"Explicit Missing Values (NaN) : {sum(health['explicit_nulls'].values())}")
    print(f"Blank String Anomalies        : {health['blank_string_values']}")
    print(f"Target Churn Distribution     : {health['target_distribution']}")
    print(f"Overall Churn Rate            : {health['churn_rate_percent']}%")
    print("="*50 + "\n")
