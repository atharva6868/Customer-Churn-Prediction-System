import json
import logging
import sys
from pathlib import Path
import joblib
import pandas as pd

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.features.feature_engineering import engineer_features
from src.explainability.shap_explainer import explain_individual_prediction
from src.utils.config import MODEL_FILE, PIPELINE_FILE, METADATA_FILE, DEFAULT_OPTIMAL_THRESHOLD

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Global In-Memory Artifact Cache
_MODEL = None
_PREPROCESSOR = None
_METADATA = None


def get_production_artifacts():
    """Loads and caches serialized model, preprocessing pipeline, and metadata."""
    global _MODEL, _PREPROCESSOR, _METADATA
    
    if _MODEL is None or _PREPROCESSOR is None or _METADATA is None:
        if not MODEL_FILE.exists() or not PIPELINE_FILE.exists() or not METADATA_FILE.exists():
            raise FileNotFoundError("Production model artifacts missing! Please run 'python -m src.models.train' first.")
            
        logger.info("Loading production ML model artifacts into memory...")
        _MODEL = joblib.load(MODEL_FILE)
        _PREPROCESSOR = joblib.load(PIPELINE_FILE)
        with open(METADATA_FILE, "r") as f:
            _METADATA = json.load(f)
            
    return _MODEL, _PREPROCESSOR, _METADATA


def predict_single_customer(customer_dict: dict) -> dict:
    """
    Inference endpoint for a single customer raw attribute dictionary.
    
    Args:
        customer_dict: Raw input customer feature dictionary.
        
    Returns:
        Structured prediction result dictionary with SHAP explainability.
    """
    model, preprocessor, metadata = get_production_artifacts()
    df_raw = pd.DataFrame([customer_dict])
    
    explanation = explain_individual_prediction(
        model=model,
        preprocessor=preprocessor,
        raw_customer_df=df_raw,
        feature_names=metadata["feature_names"]
    )
    
    return explanation


def predict_batch_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Inference endpoint for bulk CSV batch prediction DataFrame.
    
    Args:
        df_raw: Input pandas DataFrame containing multiple customer records.
        
    Returns:
        pandas DataFrame with ChurnProbability, ChurnPrediction, and RiskLevel appended.
    """
    model, preprocessor, metadata = get_production_artifacts()
    threshold = metadata.get("optimal_threshold", DEFAULT_OPTIMAL_THRESHOLD)
    
    df_out = df_raw.copy()
    df_feat = engineer_features(df_out)
    
    X_input = df_feat.drop(columns=["customerID", "Churn"], errors="ignore")
    X_trans = preprocessor.transform(X_input)
    
    probs = model.predict_proba(X_trans)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    risk_levels = []
    for p in probs:
        if p < 0.30:
            risk_levels.append("Low")
        elif p <= 0.60:
            risk_levels.append("Medium")
        else:
            risk_levels.append("High")
            
    df_out["ChurnProbability"] = (probs * 100).round(2)
    df_out["ChurnPrediction"] = preds
    df_out["RiskLevel"] = risk_levels
    
    return df_out
