import json
import logging
import sys
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import pandas as pd

# Ensure project root is in sys.path when starting uvicorn app.api:app
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models.predict import get_production_artifacts, predict_single_customer, predict_batch_dataframe
from src.utils.config import METADATA_FILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production REST API for Enterprise Customer Churn Risk Scoring & Retention Recommendations.",
    version="1.0.0"
)


class CustomerPayload(BaseModel):
    customerID: Optional[str] = Field("CUST-001", description="Unique Customer ID string")
    gender: str = Field("Female", description="Customer gender ('Female' or 'Male')")
    SeniorCitizen: int = Field(0, description="Senior citizen indicator (0 or 1)")
    Partner: str = Field("No", description="Partner status ('Yes' or 'No')")
    Dependents: str = Field("No", description="Dependents status ('Yes' or 'No')")
    tenure: int = Field(6, description="Tenure in months")
    PhoneService: str = Field("Yes", description="Phone service ('Yes' or 'No')")
    MultipleLines: str = Field("No", description="Multiple lines ('Yes', 'No', 'No phone service')")
    InternetService: str = Field("Fiber optic", description="Internet provider ('DSL', 'Fiber optic', 'No')")
    OnlineSecurity: str = Field("No", description="Online security ('Yes', 'No', 'No internet service')")
    OnlineBackup: str = Field("No", description="Online backup ('Yes', 'No', 'No internet service')")
    DeviceProtection: str = Field("No", description="Device protection ('Yes', 'No', 'No internet service')")
    TechSupport: str = Field("No", description="Tech support ('Yes', 'No', 'No internet service')")
    StreamingTV: str = Field("No", description="Streaming TV ('Yes', 'No', 'No internet service')")
    StreamingMovies: str = Field("No", description="Streaming Movies ('Yes', 'No', 'No internet service')")
    Contract: str = Field("Month-to-month", description="Contract term ('Month-to-month', 'One year', 'Two year')")
    PaperlessBilling: str = Field("Yes", description="Paperless billing ('Yes' or 'No')")
    PaymentMethod: str = Field("Electronic check", description="Payment method string")
    MonthlyCharges: float = Field(85.00, description="Monthly billing amount ($)")
    TotalCharges: float = Field(510.00, description="Total lifetime billing amount ($)")


@app.on_event("startup")
def startup_event():
    """Pre-loads production model artifacts into memory on application start."""
    logger.info("Initializing FastAPI server and pre-loading ML model artifacts...")
    get_production_artifacts()


@app.get("/", status_code=status.HTTP_200_OK)
def root():
    return {
        "service": "Customer Churn Prediction API",
        "status": "healthy",
        "version": "1.0.0",
        "endpoints": ["/health", "/predict", "/predict/batch"]
    }


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {"status": "UP", "model_loaded": True}


@app.post("/predict", status_code=status.HTTP_200_OK)
def predict_churn(payload: CustomerPayload):
    try:
        cust_dict = payload.dict()
        result = predict_single_customer(cust_dict)
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", status_code=status.HTTP_200_OK)
def predict_churn_batch(payloads: List[CustomerPayload]):
    try:
        records = [p.dict() for p in payloads]
        df_raw = pd.DataFrame(records)
        df_res = predict_batch_dataframe(df_raw)
        return df_res.to_dict(orient="records")
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
