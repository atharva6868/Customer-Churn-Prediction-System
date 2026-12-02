import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.features.feature_engineering import (
    create_tenure_groups,
    calculate_total_services,
    calculate_financial_ratios,
    create_risk_indicator_flags,
    engineer_features
)


@pytest.fixture
def sample_clean_df():
    """Provides a sample cleaned dataframe matching dataset schema."""
    data = {
        "customerID": ["001", "002"],
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "No"],
        "tenure": [1, 50],
        "PhoneService": ["Yes", "Yes"],
        "MultipleLines": ["No", "Yes"],
        "InternetService": ["Fiber optic", "DSL"],
        "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["No", "Yes"],
        "DeviceProtection": ["No", "No"],
        "TechSupport": ["No", "Yes"],
        "StreamingTV": ["Yes", "No"],
        "StreamingMovies": ["Yes", "No"],
        "Contract": ["Month-to-month", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Bank transfer (automatic)"],
        "MonthlyCharges": [95.00, 60.00],
        "TotalCharges": [95.00, 3000.00],
        "Churn": [1, 0]
    }
    return pd.DataFrame(data)


def test_create_tenure_groups(sample_clean_df):
    """Tests tenure bucketing into discrete lifecycle categories."""
    df_res = create_tenure_groups(sample_clean_df)
    assert "tenure_group" in df_res.columns
    assert df_res.loc[0, "tenure_group"] == "0-12 Months"
    assert df_res.loc[1, "tenure_group"] == "48-60 Months"


def test_calculate_total_services(sample_clean_df):
    """Tests active service counts and service density calculations."""
    df_res = calculate_total_services(sample_clean_df)
    assert "total_services" in df_res.columns
    assert "service_density" in df_res.columns
    # Row 0: PhoneService(Yes), Internet(Fiber), StreamingTV(Yes), StreamingMovies(Yes) = 4
    assert df_res.loc[0, "total_services"] == 4
    assert round(df_res.loc[0, "service_density"], 2) == 0.44


def test_calculate_financial_ratios(sample_clean_df):
    """Tests avg_monthly_charges and charge_difference calculations."""
    df_res = calculate_financial_ratios(sample_clean_df)
    assert "avg_monthly_charges" in df_res.columns
    assert "charge_difference" in df_res.columns
    # Row 0: TotalCharges 95.0 / (1 + 1) = 47.5
    assert df_res.loc[0, "avg_monthly_charges"] == 47.5
    assert df_res.loc[0, "charge_difference"] == 47.5  # 95.0 - 47.5


def test_create_risk_indicator_flags(sample_clean_df):
    """Tests risk and protection binary indicator flags."""
    df_res = create_risk_indicator_flags(sample_clean_df)
    assert df_res.loc[0, "is_month_to_month"] == 1
    assert df_res.loc[1, "is_month_to_month"] == 0
    assert df_res.loc[0, "is_electronic_check"] == 1
    assert df_res.loc[0, "is_fiber_optic"] == 1
    assert df_res.loc[0, "has_security_or_support"] == 0
    assert df_res.loc[1, "has_security_or_support"] == 1


def test_engineer_features_end_to_end(sample_clean_df):
    """Tests end-to-end feature engineering pipeline execution."""
    df_feat = engineer_features(sample_clean_df)
    assert df_feat.shape[1] == sample_clean_df.shape[1] + 9
    assert df_feat.isnull().sum().sum() == 0
