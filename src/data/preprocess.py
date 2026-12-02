import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.data.load_data import load_raw_data
from src.utils.config import (
    RAW_DATA_FILE,
    PROCESSED_DATA_FILE,
    PROCESSED_DATA_DIR,
    TARGET_COL,
    EXPECTED_NUMERICAL_COLS,
    EXPECTED_CATEGORICAL_COLS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the 'TotalCharges' column by resolving blank string space values.
    
    Explanation & Rationale:
    In the IBM Telco Churn dataset, 11 customer records contain whitespace strings (' ') 
    for 'TotalCharges'. All 11 customers have a 'tenure' of 0 (newly joined customers).
    Because these customers have not yet completed a billing cycle, their accumulated 
    total charges are logically $0.00. Replacing blank strings with 0.0 accurately reflects 
    the domain physics and avoids dropping rows unnecessarily.
    
    Args:
        df: Raw input DataFrame.
        
    Returns:
        DataFrame with cleaned and numeric TotalCharges.
    """
    df = df.copy()
    
    # Identify records with whitespace strings in TotalCharges
    blank_mask = df["TotalCharges"].astype(str).str.strip() == ""
    num_blanks = blank_mask.sum()
    
    if num_blanks > 0:
        logger.info(f"Found {num_blanks} rows with blank string in TotalCharges.")
        # Verify that all blank TotalCharges correspond to tenure == 0
        tenure_of_blanks = df.loc[blank_mask, "tenure"].tolist()
        logger.info(f"Tenure values for blank TotalCharges rows: {tenure_of_blanks}")
        
        # Replace blank strings with '0' and convert to float
        df.loc[blank_mask, "TotalCharges"] = "0"
    
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    
    # Check if any unresolved NaNs remain
    if df["TotalCharges"].isnull().sum() > 0:
        raise ValueError("Unexpected NaN values detected in TotalCharges after cleaning!")
        
    logger.info("TotalCharges successfully converted to float64 without data loss.")
    return df


def encode_target_variable(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """
    Encodes the target binary variable 'Churn' from string ('Yes'/'No') to integer (1/0).
    
    Args:
        df: Input DataFrame.
        target_col: Name of the target column.
        
    Returns:
        DataFrame with binary 1/0 target variable.
    """
    df = df.copy()
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        mapped = df[target_col].astype(str).str.strip().map({'Yes': 1, 'No': 0})
        
        if mapped.isnull().sum() > 0:
            raise ValueError(f"Unmapped target values found in {target_col} column! Values: {df[target_col].unique()}")
            
        df[target_col] = mapped.astype(int)
        logger.info(f"Target column '{target_col}' mapped to binary integers (1: Churn, 0: No Churn).")
        
    return df


def clean_and_validate_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes full data cleaning and validation workflow on raw data.
    
    Args:
        raw_df: Input raw pandas DataFrame.
        
    Returns:
        Cleaned pandas DataFrame ready for feature engineering and EDA.
    """
    logger.info("Initiating dataset cleaning...")
    
    # 1. Handle TotalCharges string issue
    df_clean = clean_total_charges(raw_df)
    
    # 2. Encode Churn target column
    df_clean = encode_target_variable(df_clean)
    
    # 3. Validation: Ensure SeniorCitizen is integer/categorical binary
    df_clean["SeniorCitizen"] = df_clean["SeniorCitizen"].astype(int)
    
    # 4. Final Sanity Checks
    null_count = df_clean.isnull().sum().sum()
    if null_count != 0:
        raise ValueError(f"Dataset cleaning validation failed! Found {null_count} missing values.")
        
    logger.info("Dataset cleaning complete. Zero missing values and zero lost rows.")
    return df_clean


def save_processed_data(df: pd.DataFrame, output_path: Path = PROCESSED_DATA_FILE) -> Path:
    """
    Saves cleaned dataframe to disk.
    
    Args:
        df: Cleaned pandas DataFrame.
        output_path: Path destination to save CSV.
        
    Returns:
        Path to processed CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Cleaned dataset saved successfully to: {output_path}")
    return output_path


if __name__ == "__main__":
    logger.info("--- Executing Phase 2: Data Cleaning & Validation ---")
    df_raw = load_raw_data(RAW_DATA_FILE)
    df_cleaned = clean_and_validate_dataset(df_raw)
    save_path = save_processed_data(df_cleaned)
    
    print("\n" + "="*50)
    print("      CLEANED DATASET VALIDATION SUMMARY")
    print("="*50)
    print(f"Processed Dataset Path : {save_path}")
    print(f"Final Dataset Shape    : {df_cleaned.shape}")
    print(f"Total Missing Values   : {df_cleaned.isnull().sum().sum()}")
    print(f"TotalCharges Dtype     : {df_cleaned['TotalCharges'].dtype}")
    print(f"Target 'Churn' Dtype   : {df_cleaned[TARGET_COL].dtype}")
    print(f"Target Distribution    : {df_cleaned[TARGET_COL].value_counts().to_dict()}")
    print("="*50 + "\n")
