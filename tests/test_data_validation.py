import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data.load_data import validate_raw_schema
from src.data.preprocess import clean_total_charges, encode_target_variable, clean_and_validate_dataset
from src.utils.config import TARGET_COL, EXPECTED_NUMERICAL_COLS, EXPECTED_CATEGORICAL_COLS, ID_COL


@pytest.fixture
def sample_raw_data():
    """Provides a sample raw dataframe containing expected columns and edge case blank TotalCharges."""
    data = {
        "customerID": ["001", "002", "003"],
        "gender": ["Female", "Male", "Male"],
        "SeniorCitizen": [0, 0, 1],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "No"],
        "tenure": [1, 0, 12],
        "PhoneService": ["No", "Yes", "Yes"],
        "MultipleLines": ["No phone service", "No", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "No", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "No", "No internet service"],
        "TechSupport": ["No", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "No", "No internet service"],
        "Contract": ["Month-to-month", "Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
        "MonthlyCharges": [29.85, 70.70, 20.00],
        "TotalCharges": ["29.85", " ", "240.00"],
        "Churn": ["No", "Yes", "No"]
    }
    return pd.DataFrame(data)


def test_validate_raw_schema(sample_raw_data):
    """Tests that valid raw dataset schema passes validation."""
    assert validate_raw_schema(sample_raw_data) is True


def test_validate_raw_schema_missing_col(sample_raw_data):
    """Tests that missing mandatory column raises ValueError."""
    invalid_df = sample_raw_data.drop(columns=["MonthlyCharges"])
    with pytest.raises(ValueError, match="Schema validation failed!"):
        validate_raw_schema(invalid_df)


def test_clean_total_charges_blanks(sample_raw_data):
    """Tests that blank space strings in TotalCharges for tenure=0 are safely replaced with 0.0."""
    cleaned_df = clean_total_charges(sample_raw_data)
    assert cleaned_df["TotalCharges"].dtype == np.float64
    assert cleaned_df.loc[cleaned_df["tenure"] == 0, "TotalCharges"].values[0] == 0.0


def test_encode_target_variable(sample_raw_data):
    """Tests target column encoding from 'Yes'/'No' to 1/0 integer values."""
    encoded_df = encode_target_variable(sample_raw_data)
    assert set(encoded_df[TARGET_COL].unique()) == {0, 1}
    assert encoded_df.loc[0, TARGET_COL] == 0
    assert encoded_df.loc[1, TARGET_COL] == 1


def test_clean_and_validate_dataset(sample_raw_data):
    """Tests end-to-end dataset cleaning pipeline fixture."""
    clean_df = clean_and_validate_dataset(sample_raw_data)
    assert clean_df.isnull().sum().sum() == 0
    assert clean_df["TotalCharges"].dtype == np.float64
    assert clean_df[TARGET_COL].dtype == int
