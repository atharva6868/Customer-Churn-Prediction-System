import os
from pathlib import Path

# Project Root Directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Data Directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model Directory
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# File Paths
RAW_DATA_FILE = RAW_DATA_DIR / "Telco-Customer-Churn.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "cleaned_churn_data.csv"
MODEL_FILE = MODELS_DIR / "best_model.pkl"
PIPELINE_FILE = MODELS_DIR / "preprocessing_pipeline.pkl"
METADATA_FILE = MODELS_DIR / "model_metadata.json"

# Dataset Acquisition URL (IBM Telco Customer Churn dataset)
DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

# Global Constants & Seeds
RANDOM_SEED = 42
TEST_SIZE = 0.20
TARGET_COL = "Churn"
ID_COL = "customerID"

# Raw Feature Definitions
EXPECTED_NUMERICAL_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

EXPECTED_CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

# Engineered Feature Definitions for Model Input
NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "total_services",
    "service_density",
    "avg_monthly_charges",
    "charge_difference"
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
    "is_month_to_month",
    "is_electronic_check",
    "is_fiber_optic",
    "has_security_or_support"
]

# Risk Threshold Constants
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60
DEFAULT_OPTIMAL_THRESHOLD = 0.35
