import pytest
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data.load_data import load_raw_data
from src.data.preprocess import clean_and_validate_dataset
from src.features.feature_engineering import engineer_features
from src.data.preprocess_pipeline import (
    create_preprocessing_pipeline,
    split_and_preprocess_data,
    get_transformed_feature_names
)
from src.utils.config import RAW_DATA_FILE, PIPELINE_FILE, RANDOM_SEED, TEST_SIZE


@pytest.fixture
def sample_engineered_df():
    """Loads and returns a small engineered dataframe."""
    df_raw = load_raw_data(RAW_DATA_FILE)
    df_clean = clean_and_validate_dataset(df_raw)
    df_feat = engineer_features(df_clean)
    return df_feat


def test_stratified_split_proportions(sample_engineered_df):
    """Tests that train and test splits strictly maintain identical target class proportions."""
    X_tr, X_te, y_tr, y_te, feat_names, _ = split_and_preprocess_data(sample_engineered_df, save_pipeline=False)
    
    overall_churn_rate = sample_engineered_df["Churn"].mean()
    train_churn_rate = y_tr.mean()
    test_churn_rate = y_te.mean()
    
    assert abs(train_churn_rate - overall_churn_rate) < 0.01
    assert abs(test_churn_rate - overall_churn_rate) < 0.01
    assert abs(train_churn_rate - test_churn_rate) < 0.005


def test_pipeline_transformation_shapes_and_nans(sample_engineered_df):
    """Tests transformed array shapes and verifies zero NaNs exist post-transformation."""
    X_tr, X_te, y_tr, y_te, feat_names, _ = split_and_preprocess_data(sample_engineered_df, save_pipeline=False)
    
    assert X_tr.ndim == 2
    assert X_te.ndim == 2
    assert X_tr.shape[1] == X_te.shape[1] == len(feat_names)
    assert np.isnan(X_tr).sum() == 0
    assert np.isnan(X_te).sum() == 0


def test_pipeline_serialization_and_deserialization(sample_engineered_df, tmp_path):
    """Tests saving and reloading fitted preprocessing pipeline with joblib."""
    temp_pipeline_path = tmp_path / "test_pipeline.pkl"
    X_tr, X_te, y_tr, y_te, feat_names, fitted_pipe = split_and_preprocess_data(
        sample_engineered_df,
        save_pipeline=True,
        pipeline_path=temp_pipeline_path
    )
    
    assert temp_pipeline_path.exists()
    loaded_pipe = joblib.load(temp_pipeline_path)
    
    # Verify loaded pipeline yields identical transformations
    X_te_reloaded = loaded_pipe.transform(sample_engineered_df.drop(columns=["customerID", "Churn"]).iloc[:10])
    X_te_original = fitted_pipe.transform(sample_engineered_df.drop(columns=["customerID", "Churn"]).iloc[:10])
    
    np.testing.assert_array_almost_equal(X_te_reloaded, X_te_original)


def test_handle_unseen_categorical_levels(sample_engineered_df):
    """Tests that OneHotEncoder handles unseen categorical categories gracefully with handle_unknown='ignore'."""
    X_tr, X_te, y_tr, y_te, feat_names, preprocessor = split_and_preprocess_data(sample_engineered_df, save_pipeline=False)
    
    # Create unseen category in PaymentMethod
    test_sample = sample_engineered_df.drop(columns=["customerID", "Churn"]).iloc[:2].copy()
    test_sample.loc[0, "PaymentMethod"] = "Crypto Payment"
    
    # Transforming unseen level should not raise KeyError or error
    transformed = preprocessor.transform(test_sample)
    assert transformed.shape[1] == len(feat_names)
    assert np.isnan(transformed).sum() == 0
