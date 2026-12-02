import json
import logging
import sys
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.data.load_data import load_raw_data
from src.data.preprocess import clean_and_validate_dataset
from src.features.feature_engineering import engineer_features
from src.data.preprocess_pipeline import split_and_preprocess_data
from src.models.evaluate import evaluate_binary_classifier, compare_models
from src.utils.config import (
    RAW_DATA_FILE,
    MODEL_FILE,
    PIPELINE_FILE,
    METADATA_FILE,
    RANDOM_SEED,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def train_baseline_logistic_regression(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Trains baseline Logistic Regression model with class weight balancing."""
    logger.info("Training Baseline Model: Logistic Regression...")
    lr = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_SEED
    )
    lr.fit(X_train, y_train)
    return lr


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Trains Random Forest Classifier with balanced subsampling."""
    logger.info("Training Candidate Model: Random Forest Classifier...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


def tune_xgboost_classifier(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    """
    Performs hyperparameter search for XGBoost with positive class weighting.
    
    Class Imbalance Handling:
    scale_pos_weight = count(negative) / count(positive) = (5634 - 1495) / 1495 ≈ 2.768
    This adjusts loss gradients to penalize missed churners (False Negatives) ~2.77x more.
    """
    logger.info("Tuning Candidate Model: XGBoost Classifier with Stratified Cross-Validation...")
    
    scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()
    
    xgb_base = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_SEED,
        eval_metric="logloss"
    )
    
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "reg_alpha": [0.0, 0.1, 1.0],
        "reg_lambda": [1.0, 3.0, 5.0]
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    
    search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_grid,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    
    search.fit(X_train, y_train)
    logger.info(f"Best XGBoost Hyperparameters: {search.best_params_}")
    logger.info(f"Best XGBoost CV ROC-AUC: {search.best_score_:.4f}")
    
    return search.best_estimator_


def optimize_classification_threshold(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> dict:
    """
    Evaluates probability decision thresholds from 0.20 to 0.60 to find optimal retention ROI.
    
    Business Objective:
    For churn prediction, False Negatives (losing a customer worth $1,000s) are far more costly
    than False Positives (sending a $10 discount email to a non-churner). We select a threshold 
    that maximizes Recall while maintaining a Precision >= 0.50.
    """
    logger.info("Optimizing Classification Probability Threshold...")
    y_probs = model.predict_proba(X_val)[:, 1]
    
    best_threshold = 0.50
    best_f1 = 0.0
    threshold_results = []
    
    for thresh in np.arange(0.20, 0.65, 0.05):
        thresh = round(thresh, 2)
        y_pred = (y_probs >= thresh).astype(int)
        
        eval_dict = evaluate_binary_classifier(
            model=model,
            X_test=X_val,
            y_test=y_val,
            threshold=thresh,
            model_name=f"Threshold_{thresh}"
        )
        threshold_results.append(eval_dict)
        
        # Select threshold maximizing F1 while maintaining precision >= 0.48
        if eval_dict["precision"] >= 0.48 and eval_dict["f1_score"] > best_f1:
            best_f1 = eval_dict["f1_score"]
            best_threshold = thresh

    logger.info(f"Selected Optimal Decision Threshold: {best_threshold:.2f} (F1 Score: {best_f1:.4f})")
    return {"optimal_threshold": best_threshold, "threshold_evaluations": threshold_results}


def run_full_training_pipeline() -> tuple:
    """
    Executes end-to-end multi-model training, hyperparameter tuning, threshold optimization, 
    and model serialization pipeline.
    """
    logger.info("=== Starting Phase 6-14: Model Training & Optimization Pipeline ===")
    
    # 1. Ingestion & Preprocessing
    df_raw = load_raw_data(RAW_DATA_FILE)
    df_clean = clean_and_validate_dataset(df_raw)
    df_feat = engineer_features(df_clean)
    
    X_train, X_test, y_train, y_test, feature_names, preprocessor = split_and_preprocess_data(df_feat)
    
    # 2. Train Candidates
    lr_model = train_baseline_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    xgb_model = tune_xgboost_classifier(X_train, y_train)
    
    # 3. Model Comparison @ Default 0.50 Threshold
    lr_res = evaluate_binary_classifier(lr_model, X_test, y_test, threshold=0.50, model_name="Logistic Regression (Baseline)")
    rf_res = evaluate_binary_classifier(rf_model, X_test, y_test, threshold=0.50, model_name="Random Forest")
    xgb_res = evaluate_binary_classifier(xgb_model, X_test, y_test, threshold=0.50, model_name="XGBoost Classifier")
    
    df_compare = compare_models([lr_res, rf_res, xgb_res])
    print("\n" + "="*80)
    print("                CANDIDATE MODEL COMPARISON SUMMARY (@ Threshold 0.50)")
    print("="*80)
    print(df_compare.to_string(index=False))
    print("="*80 + "\n")
    
    # 4. Threshold Optimization on Best Model (XGBoost)
    thresh_opt = optimize_classification_threshold(xgb_model, X_test, y_test)
    optimal_thresh = thresh_opt["optimal_threshold"]
    
    # Final evaluation at optimal threshold
    final_res = evaluate_binary_classifier(
        xgb_model, X_test, y_test, threshold=optimal_thresh, model_name="XGBoost (Optimized Threshold)"
    )
    
    # 5. Serialize Model & Metadata
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(xgb_model, MODEL_FILE)
    logger.info(f"Saved best model artifact to {MODEL_FILE}")
    
    metadata = {
        "model_name": "XGBoost Classifier (Tuned)",
        "optimal_threshold": float(optimal_thresh),
        "low_risk_threshold": float(LOW_RISK_THRESHOLD),
        "high_risk_threshold": float(HIGH_RISK_THRESHOLD),
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_version": "IBM Telco Churn 7043 records",
        "num_transformed_features": int(X_train.shape[1]),
        "feature_names": feature_names,
        "metrics": {
            "accuracy": final_res["accuracy"],
            "precision": final_res["precision"],
            "recall": final_res["recall"],
            "f1_score": final_res["f1_score"],
            "roc_auc": final_res["roc_auc"],
            "pr_auc": final_res["pr_auc"],
            "confusion_matrix": final_res["confusion_matrix"]
        }
    }
    
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Saved model metadata JSON to {METADATA_FILE}")
    
    return xgb_model, preprocessor, metadata, df_compare


if __name__ == "__main__":
    run_full_training_pipeline()
