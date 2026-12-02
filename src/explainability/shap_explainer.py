import json
import logging
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.features.feature_engineering import engineer_features
from src.utils.config import MODEL_FILE, PIPELINE_FILE, METADATA_FILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_shap_explainer(model, X_train_sample: np.ndarray):
    """
    Instantiates SHAP TreeExplainer or Explainer for model predictions.
    
    Args:
        model: Fitted XGBoost or Tree-based model.
        X_train_sample: Background preprocessed training feature matrix.
        
    Returns:
        Fitted SHAP explainer instance.
    """
    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = shap.Explainer(model, X_train_sample)
    return explainer


def get_global_shap_importance(explainer, X_sample: np.ndarray, feature_names: list, top_k: int = 15) -> pd.DataFrame:
    """
    Computes global feature importance via mean absolute SHAP values.
    
    Args:
        explainer: Fitted SHAP explainer object.
        X_sample: Feature matrix sample.
        feature_names: Transformed feature names.
        top_k: Number of top features to return.
        
    Returns:
        pandas DataFrame with Feature name and Mean Absolute SHAP Importance.
    """
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Class 1 (Churn) SHAP values
        
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    
    df_imp = pd.DataFrame({
        "Feature": feature_names,
        "Mean_SHAP_Importance": mean_abs_shap
    }).sort_values(by="Mean_SHAP_Importance", ascending=False).head(top_k)
    
    return df_imp


def format_feature_description(feature_name: str) -> str:
    """Translates technical encoded feature names into human-readable business descriptions."""
    clean_name = feature_name
    if "Contract_Month-to-month" in feature_name:
        return "Month-to-Month Contract"
    elif "Contract_Two year" in feature_name:
        return "Two-Year Contract"
    elif "Contract_One year" in feature_name:
        return "One-Year Contract"
    elif "InternetService_Fiber optic" in feature_name:
        return "Fiber Optic Internet Service"
    elif "PaymentMethod_Electronic check" in feature_name:
        return "Electronic Check Payment"
    elif "TechSupport_No" in feature_name:
        return "No Technical Support Service"
    elif "OnlineSecurity_No" in feature_name:
        return "No Online Security Protection"
    elif "tenure_group_0-12 Months" in feature_name:
        return "New Customer Tenure (0-12 Months)"
    elif "has_security_or_support_0" in feature_name:
        return "Lacks Security & Tech Support Bundle"
    elif "MonthlyCharges" == feature_name:
        return "High Monthly Subscription Charges"
    elif "tenure" == feature_name:
        return "Customer Relationship Tenure (Months)"
    elif "charge_difference" == feature_name:
        return "Monthly Charge Variance vs Average"
    
    return clean_name.replace("_", " ").title()


def explain_individual_prediction(
    model,
    preprocessor,
    raw_customer_df: pd.DataFrame,
    feature_names: list,
    top_k: int = 5
) -> dict:
    """
    Generates local SHAP feature attributions and actionable business recommendations 
    for a single customer input.
    
    Args:
        model: Fitted XGBoost classifier.
        preprocessor: Fitted ColumnTransformer pipeline.
        raw_customer_df: Single row DataFrame containing raw customer features.
        feature_names: Transformed feature names.
        top_k: Number of top positive/negative drivers to return.
        
    Returns:
        Dictionary containing churn probability, risk level, top risk drivers, 
        top retention anchors, and actionable business retention recommendations.
    """
    # 1. Feature Engineering & Preprocessing
    df_feat = engineer_features(raw_customer_df)
    X_input = df_feat.drop(columns=["customerID", "Churn"], errors="ignore")
    X_trans = preprocessor.transform(X_input)
    
    # 2. Probability & Risk Classification
    churn_prob = float(model.predict_proba(X_trans)[0, 1])
    
    if churn_prob < 0.30:
        risk_level = "LOW"
    elif churn_prob <= 0.60:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    # 3. Local SHAP Attribution
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_trans)[0]
    
    df_shap = pd.DataFrame({
        "raw_feature": feature_names,
        "feature_description": [format_feature_description(f) for f in feature_names],
        "shap_value": shap_vals,
        "feature_value": X_trans[0]
    })
    
    # Positive SHAP = Pushing towards Churn | Negative SHAP = Pushing towards Retention
    risk_drivers = df_shap[df_shap["shap_value"] > 0].sort_values(by="shap_value", ascending=False).head(top_k)
    retention_anchors = df_shap[df_shap["shap_value"] < 0].sort_values(by="shap_value", ascending=True).head(top_k)
    
    # 4. Actionable Retention Recommendations
    recommendations = []
    top_driver_names = set(risk_drivers["raw_feature"].tolist())
    
    if any("Contract_Month-to-month" in f or "is_month_to_month" in f for f in top_driver_names):
        recommendations.append("Offer a 15% discount on converting to a 1-Year or 2-Year annual contract.")
    if any("TechSupport_No" in f or "OnlineSecurity_No" in f or "has_security_or_support" in f for f in top_driver_names):
        recommendations.append("Offer a 3-month free trial of the Technical Support & Online Security bundle.")
    if any("MonthlyCharges" in f or "charge_difference" in f for f in top_driver_names):
        recommendations.append("Review billing package and propose an optimized lower-cost service tier.")
    if any("PaymentMethod_Electronic check" in f or "is_electronic_check" in f for f in top_driver_names):
        recommendations.append("Incentivize enrollment in automatic bank transfer with a $5 monthly bill credit.")
    if not recommendations:
        recommendations.append("Initiate proactive customer success check-in call to review satisfaction.")
        
    return {
        "churn_probability": round(churn_prob, 4),
        "churn_probability_percent": round(churn_prob * 100, 1),
        "prediction": 1 if churn_prob >= 0.50 else 0,
        "risk_level": risk_level,
        "top_risk_drivers": risk_drivers[["feature_description", "shap_value"]].to_dict(orient="records"),
        "top_retention_anchors": retention_anchors[["feature_description", "shap_value"]].to_dict(orient="records"),
        "retention_recommendations": recommendations
    }


if __name__ == "__main__":
    logger.info("--- Executing Phase 13: SHAP Explainability Test ---")
    model = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PIPELINE_FILE)
    
    # Test Customer Data
    sample_customer = pd.DataFrame([{
        "customerID": "TEST-001",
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
        "TotalCharges": 170.00,
        "Churn": "Yes"
    }])
    
    with open(METADATA_FILE, "r") as f:
        meta = json.load(f)
        
    explanation = explain_individual_prediction(model, preprocessor, sample_customer, meta["feature_names"])
    
    print("\n" + "="*60)
    print("         INDIVIDUAL CUSTOMER EXPLAINABILITY REPORT")
    print("="*60)
    print(f"Churn Probability : {explanation['churn_probability_percent']}%")
    print(f"Risk Level        : {explanation['risk_level']}")
    print(f"Prediction        : {'CHURN (1)' if explanation['prediction'] == 1 else 'RETAINED (0)'}")
    print("\nTop Factors Driving Churn Risk:")
    for d in explanation["top_risk_drivers"]:
        print(f"  + {d['feature_description']} (SHAP Impact: +{d['shap_value']:.4f})")
    print("\nActionable Retention Recommendations:")
    for r in explanation["retention_recommendations"]:
        print(f"  -> {r}")
    print("="*60 + "\n")
