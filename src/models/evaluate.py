import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def evaluate_binary_classifier(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.50,
    model_name: str = "Classifier"
) -> dict:
    """
    Evaluates a binary classification model at a specified decision threshold.
    
    Args:
        model: Fitted model estimator supporting predict_proba.
        X_test: Preprocessed feature evaluation matrix.
        y_test: True target binary labels (0/1).
        threshold: Classification probability threshold for positive prediction (1).
        model_name: Descriptive string name for model logging.
        
    Returns:
        Dictionary containing all evaluation metrics and probability arrays.
    """
    # Obtain positive class probabilities P(Y=1|X)
    if hasattr(model, "predict_proba"):
        y_probs = model.predict_proba(X_test)[:, 1]
    else:
        y_probs = model.decision_function(X_test)
        
    # Apply custom probability threshold
    y_pred = (y_probs >= threshold).astype(int)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)
    cm = confusion_matrix(y_test, y_pred)
    
    tn, fp, fn, tp = cm.ravel()
    
    results = {
        "model_name": model_name,
        "threshold": round(threshold, 2),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "y_probs": y_probs,
        "y_pred": y_pred
    }
    
    logger.info(
        f"[{model_name}] Threshold: {threshold:.2f} | Acc: {acc:.4f} | Prec: {prec:.4f} | "
        f"Rec: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}"
    )
    
    return results


def compare_models(results_list: list) -> pd.DataFrame:
    """
    Constructs a formatted comparative summary DataFrame across multiple candidate models.
    
    Args:
        results_list: List of metric dictionaries returned by evaluate_binary_classifier.
        
    Returns:
        Sorted pandas DataFrame comparing candidate model performances.
    """
    records = []
    for res in results_list:
        records.append({
            "Model": res["model_name"],
            "Threshold": res["threshold"],
            "Accuracy": res["accuracy"],
            "Precision": res["precision"],
            "Recall": res["recall"],
            "F1-Score": res["f1_score"],
            "ROC-AUC": res["roc_auc"],
            "PR-AUC": res["pr_auc"],
            "False Negatives (Missed Churners)": res["confusion_matrix"]["FN"],
            "False Positives (False Alarms)": res["confusion_matrix"]["FP"]
        })
        
    df_comparison = pd.DataFrame(records).sort_values(by="PR-AUC", ascending=False)
    return df_comparison
