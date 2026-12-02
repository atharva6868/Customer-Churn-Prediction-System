import logging
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.data.load_data import load_raw_data
from src.data.preprocess import clean_and_validate_dataset
from src.features.feature_engineering import engineer_features
from src.utils.config import (
    RAW_DATA_FILE,
    PIPELINE_FILE,
    TARGET_COL,
    ID_COL,
    RANDOM_SEED,
    TEST_SIZE,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_preprocessing_pipeline(
    num_cols: list = NUMERICAL_FEATURES,
    cat_cols: list = CATEGORICAL_FEATURES
) -> ColumnTransformer:
    """
    Constructs a Scikit-Learn ColumnTransformer preprocessing pipeline.
    
    Architecture:
    - Numerical Pipeline: SimpleImputer(median) -> StandardScaler
    - Categorical Pipeline: SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')
    
    Args:
        num_cols: List of continuous numerical feature names.
        cat_cols: List of categorical feature names.
        
    Returns:
        Unfitted ColumnTransformer pipeline object.
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols)
        ],
        remainder="drop"
    )

    return preprocessor


def get_transformed_feature_names(
    preprocessor: ColumnTransformer,
    num_cols: list = NUMERICAL_FEATURES,
    cat_cols: list = CATEGORICAL_FEATURES
) -> list:
    """
    Extracts explicit feature names from fitted ColumnTransformer.
    
    Args:
        preprocessor: Fitted ColumnTransformer instance.
        num_cols: Numerical feature column names.
        cat_cols: Categorical feature column names.
        
    Returns:
        List of feature name strings corresponding to transformed array columns.
    """
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        cat_ohe_cols = list(ohe.get_feature_names_out(cat_cols))
        return list(num_cols) + cat_ohe_cols
    except Exception as e:
        logger.warning(f"Could not extract OHE feature names automatically: {e}")
        return [f"feature_{i}" for i in range(preprocessor.transform)]


def split_and_preprocess_data(
    df: pd.DataFrame,
    save_pipeline: bool = True,
    pipeline_path: Path = PIPELINE_FILE
) -> tuple:
    """
    Executes stratified train/test split and fits preprocessing pipeline on train set only.
    
    Strict Leakage Guarantee:
    preprocessor.fit_transform(X_train) fits imputer medians, scaler means, and OHE categories 
    ONLY on X_train. X_test is transformed using preprocessor.transform(X_test).
    
    Args:
        df: Input feature-engineered DataFrame.
        save_pipeline: Whether to serialize fitted pipeline to disk.
        pipeline_path: Path to save serialized joblib file.
        
    Returns:
        Tuple: (X_train_trans, X_test_trans, y_train, y_test, feature_names, preprocessor)
    """
    logger.info("Initiating train/test split and dataset preprocessing...")
    
    X = df.drop(columns=[ID_COL, TARGET_COL])
    y = df[TARGET_COL].values
    
    # 80/20 Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED
    )
    
    logger.info(f"Train Set Shape: {X_train.shape} | Target Class Balance: {np.bincount(y_train)}")
    logger.info(f"Test Set Shape : {X_test.shape} | Target Class Balance: {np.bincount(y_test)}")
    
    # Instantiate & Fit Pipeline ONLY on Training Data
    preprocessor = create_preprocessing_pipeline()
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    feature_names = get_transformed_feature_names(preprocessor)
    
    logger.info(f"Successfully transformed data into matrix of {X_train_trans.shape[1]} encoded features.")
    
    if save_pipeline:
        pipeline_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, pipeline_path)
        logger.info(f"Saved fitted preprocessing pipeline to: {pipeline_path}")
        
    return X_train_trans, X_test_trans, y_train, y_test, feature_names, preprocessor


if __name__ == "__main__":
    logger.info("--- Executing Phase 5: Preprocessing Pipeline & Stratified Split ---")
    df_raw = load_raw_data(RAW_DATA_FILE)
    df_clean = clean_and_validate_dataset(df_raw)
    df_engineered = engineer_features(df_clean)
    
    X_tr, X_te, y_tr, y_te, feat_names, pipeline = split_and_preprocess_data(df_engineered)
    
    print("\n" + "="*60)
    print("      PREPROCESSING PIPELINE EXECUTION SUMMARY")
    print("="*60)
    print(f"X_train Transformed Shape : {X_tr.shape}")
    print(f"X_test Transformed Shape  : {X_te.shape}")
    print(f"y_train Churn Proportion  : {y_tr.mean()*100:.2f}% ({y_tr.sum()} / {len(y_tr)})")
    print(f"y_test Churn Proportion   : {y_te.mean()*100:.2f}% ({y_te.sum()} / {len(y_te)})")
    print(f"Total Encoded Features    : {len(feat_names)}")
    print(f"Pipeline Serialized Path  : {PIPELINE_FILE}")
    print("="*60 + "\n")
