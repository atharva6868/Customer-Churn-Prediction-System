import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.data.preprocess import clean_and_validate_dataset
from src.data.load_data import load_raw_data
from src.utils.config import RAW_DATA_FILE, PROCESSED_DATA_FILE, TARGET_COL

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_tenure_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Categorizes continuous 'tenure' into discrete tenure bracket groups.
    
    Rationale:
    Churn behavior exhibits non-linear dropoffs across customer lifecycle stages.
    Bucketing tenure allows tree and linear models to capture non-linear retention dynamics.
    """
    df = df.copy()
    bins = [-1, 12, 24, 48, 60, 100]
    labels = ["0-12 Months", "12-24 Months", "24-48 Months", "48-60 Months", "> 60 Months"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels).astype(str)
    return df


def calculate_total_services(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates total count of active subscribed services for each customer.
    
    Rationale:
    Customers with multiple active services have higher switching costs and 
    deeper ecosystem integration, significantly reducing churn risk.
    """
    df = df.copy()
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    
    # Count services where value is 'Yes' (or non-No/No internet/No phone service)
    service_matrix = df[service_cols].apply(lambda col: col.isin(["Yes", "DSL", "Fiber optic"]))
    df["total_services"] = service_matrix.sum(axis=1)
    df["service_density"] = np.round(df["total_services"] / len(service_cols), 3)
    return df


def calculate_financial_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates historical average monthly spend and billing charge variance.
    
    Rationale:
    - avg_monthly_charges: TotalCharges / (tenure + 1). Adding 1 avoids division by zero for tenure=0.
    - charge_difference: MonthlyCharges - avg_monthly_charges. Positive value indicates recent price hikes.
    """
    df = df.copy()
    df["avg_monthly_charges"] = np.round(df["TotalCharges"] / (df["tenure"] + 1), 2)
    df["charge_difference"] = np.round(df["MonthlyCharges"] - df["avg_monthly_charges"], 2)
    return df


def create_risk_indicator_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates key domain risk and protection indicator binary flags.
    
    Rationale:
    EDA proved Month-to-Month contracts, Electronic Checks, and Fiber Optic internet 
    are high-risk churn indicators, while TechSupport/OnlineSecurity serve as protection anchors.
    """
    df = df.copy()
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["is_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["is_fiber_optic"] = (df["InternetService"] == "Fiber optic").astype(int)
    
    # Protection Bundle Flag: Customer has either TechSupport or OnlineSecurity
    has_security = df["OnlineSecurity"] == "Yes"
    has_support = df["TechSupport"] == "Yes"
    df["has_security_or_support"] = (has_security | has_support).astype(int)
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes complete reproducible feature engineering pipeline on input dataset.
    
    Data Leakage Prevention Guarantee:
    All engineered features are computed strictly row-by-row or using deterministic 
    transformations without dataset-level summary statistics (no mean/std scaling across rows).
    
    Args:
        df: Input cleaned DataFrame.
        
    Returns:
        DataFrame with new engineered features appended.
    """
    logger.info("Initiating feature engineering pipeline...")
    
    df_feat = create_tenure_groups(df)
    df_feat = calculate_total_services(df_feat)
    df_feat = calculate_financial_ratios(df_feat)
    df_feat = create_risk_indicator_flags(df_feat)
    
    new_features = [
        "tenure_group", "total_services", "service_density",
        "avg_monthly_charges", "charge_difference",
        "is_month_to_month", "is_electronic_check", "is_fiber_optic",
        "has_security_or_support"
    ]
    
    logger.info(f"Successfully engineered {len(new_features)} new features: {new_features}")
    logger.info(f"Transformed dataset shape: {df_feat.shape}")
    return df_feat


if __name__ == "__main__":
    logger.info("--- Executing Phase 4: Feature Engineering ---")
    df_raw = load_raw_data(RAW_DATA_FILE)
    df_clean = clean_and_validate_dataset(df_raw)
    df_engineered = engineer_features(df_clean)
    
    print("\n" + "="*60)
    print("        FEATURE ENGINEERING PIPELINE SUMMARY")
    print("="*60)
    print(f"Original Column Count   : {df_clean.shape[1]}")
    print(f"Engineered Column Count : {df_engineered.shape[1]}")
    print(f"New Features Added      : {df_engineered.shape[1] - df_clean.shape[1]}")
    print("\nSample Engineered Feature Rows:")
    print(df_engineered[["customerID", "tenure_group", "total_services", "charge_difference", "is_month_to_month", "has_security_or_support"]].head())
    print("="*60 + "\n")
