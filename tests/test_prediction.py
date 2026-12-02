import pytest
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models.predict import get_production_artifacts, predict_single_customer, predict_batch_dataframe
from src.utils.config import MODEL_FILE, PIPELINE_FILE, METADATA_FILE


@pytest.fixture
def sample_customer_dict():
    """Provides a raw customer input dictionary."""
    return {
        "customerID": "TEST-100",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.00,
        "TotalCharges": 170.00
    }


def test_production_artifacts_exist():
    """Tests that trained model, pipeline, and metadata files exist on disk."""
    assert MODEL_FILE.exists()
    assert PIPELINE_FILE.exists()
    assert METADATA_FILE.exists()


def test_predict_single_customer(sample_customer_dict):
    """Tests single customer prediction output structure and probability bounds."""
    res = predict_single_customer(sample_customer_dict)
    
    assert "churn_probability" in res
    assert "churn_probability_percent" in res
    assert "prediction" in res
    assert "risk_level" in res
    assert "top_risk_drivers" in res
    assert "retention_recommendations" in res
    
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["prediction"] in [0, 1]
    assert res["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert len(res["top_risk_drivers"]) > 0


def test_predict_batch_dataframe(sample_customer_dict):
    """Tests batch CSV prediction DataFrame processing."""
    df_raw = pd.DataFrame([sample_customer_dict, sample_customer_dict])
    df_res = predict_batch_dataframe(df_raw)
    
    assert "ChurnProbability" in df_res.columns
    assert "ChurnPrediction" in df_res.columns
    assert "RiskLevel" in df_res.columns
    assert len(df_res) == 2
    assert df_res["ChurnProbability"].min() >= 0.0
    assert df_res["ChurnProbability"].max() <= 100.0
