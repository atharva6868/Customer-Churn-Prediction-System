# Customer Churn Prediction System — Production End-to-End ML Pipeline

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.43+-blueviolet.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade, end-to-end Machine Learning system that predicts subscription customer churn risk, quantifies individual probability scores, extracts game-theoretic local feature attributions using **SHAP**, and generates automated retention action playbooks.

---

## 📌 Table of Contents
- [1. Business Problem \& Objectives](#1-business-problem--objectives)
- [2. System Architecture](#2-system-architecture)
- [3. Repository Structure](#3-repository-structure)
- [4. Dataset \& Schema Validation](#4-dataset--schema-validation)
- [5. Machine Learning Pipeline](#5-machine-learning-pipeline)
  - [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
  - [Feature Engineering \& Leakage Prevention](#feature-engineering--leakage-prevention)
  - [Scikit-Learn ColumnTransformer Pipeline](#scikit-learn-columntransformer-pipeline)
  - [Candidate Model Comparison](#candidate-model-comparison)
  - [Class Imbalance Handling](#class-imbalance-handling)
  - [Decision Threshold Optimization](#decision-threshold-optimization)
  - [SHAP Local \& Global Explainability](#shap-local--global-explainability)
- [6. Business Insights \& Retention Playbook](#6-business-insights--retention-playbook)
- [7. Application UI \& REST API](#7-application-ui--rest-api)
- [8. Installation \& Local Execution](#8-installation--local-execution)
- [9. Docker Containerization](#9-docker-containerization)
- [10. Automated Testing](#10-automated-testing)
- [11. AI/ML Interview Preparation Guide](#11-aiml-interview-preparation-guide)
- [12. Resume Project Bullet Points](#12-resume-project-bullet-points)
- [13. License](#13-license)

---

## 1. Business Problem & Objectives

Customer acquisition cost (CAC) in subscription telecom and SaaS industries is **5x to 7x higher** than customer retention. Identifying churn-vulnerable customers *before* they cancel enables proactive retention campaigns that protect recurring revenue.

### Core Objectives:
1. Predict probability of customer cancellation ($0.0\% \dots 100.0\%$).
2. Classify risk levels based on calibrated business thresholds:
   - **Low Risk:** $< 30\%$
   - **Medium Risk:** $30\% \dots 60\%$
   - **High Risk:** $> 60\%$
3. Explain *why* a specific customer is churning using local **SHAP** feature attribution vectors.
4. Recommend automated, personalized retention actions (e.g., contract conversion discounts, tech support bundles).

---

## 2. System Architecture

```mermaid
flowchart TD
    A[IBM Telco Raw Dataset\n7,043 Records / 21 Columns] --> B[Phase 1-2: Data Ingestion & Schema Validation\nsrc/data/load_data.py]
    B --> C[Phase 2: Cleaning & TotalCharges Handling\nsrc/data/preprocess.py]
    C --> D[Phase 3: Exploratory Data Analysis\nsrc/data/eda.py]
    C --> E[Phase 4: Feature Engineering\nsrc/features/feature_engineering.py]
    E --> F[Phase 5: Stratified 80/20 Train/Test Split\nsrc/data/preprocess_pipeline.py]
    F --> G[Scikit-Learn ColumnTransformer Pipeline\nStandardScaler + OneHotEncoder]
    G --> H[Phase 6-10: Multi-Model Training & Tuning\nLogistic Regression | Random Forest | Tuned XGBoost]
    H --> I[Phase 11: Threshold Optimization\nDecision Threshold @ 0.50]
    I --> J[Phase 13-14: Model Serialization & SHAP Explainability\nbest_model.pkl | preprocessing_pipeline.pkl | model_metadata.json]
    J --> K[Phase 15-16: Streamlit Web Dashboard\napp/streamlit_app.py]
    J --> L[Phase 23: FastAPI Production REST API\napp/api.py]
```

---

## 3. Repository Structure

```text
Customer Churn Prediction/
│
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv         <-- IBM Raw Dataset (7,043 rows, 21 cols)
│   └── processed/
│       └── cleaned_churn_data.csv           <-- Cleaned processed dataset
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_eda.ipynb                         <-- EDA plots & statistical insights
│   ├── 03_feature_engineering.ipynb         <-- Feature transformations & leakage analysis
│   ├── 04_model_training.ipynb              <-- Multi-model cross validation & evaluation
│   ├── 05_model_explainability.ipynb        <-- SHAP global and local waterfall attribution
│   └── figures/                             <-- High-resolution visual plot artifacts
│
├── src/
│   ├── data/
│   │   ├── load_data.py                     <-- Ingestion, remote download & schema validation
│   │   ├── preprocess.py                    <-- TotalCharges cleaning & binary target mapping
│   │   ├── preprocess_pipeline.py           <-- ColumnTransformer & stratified splitting
│   │   └── eda.py                           <-- Statistical report & plot generation
│   ├── features/
│   │   └── feature_engineering.py           <-- Tenure bucketing, service ratios, risk flags
│   ├── models/
│   │   ├── train.py                         <-- Multi-model training, tuning & thresholding
│   │   ├── evaluate.py                      <-- ROC-AUC, PR-AUC, Confusion Matrix metrics
│   │   └── predict.py                       <-- Production inference & batch scoring interface
│   ├── explainability/
│   │   └── shap_explainer.py                <-- SHAP TreeExplainer local attributions
│   └── utils/
│       └── config.py                        <-- Centralized configuration constants & paths
│
├── models/
│   ├── best_model.pkl                       <-- Serialized Tuned XGBoost model artifact
│   ├── preprocessing_pipeline.pkl           <-- Serialized Scikit-Learn ColumnTransformer
│   └── model_metadata.json                  <-- Thresholds, metrics & feature vocabularies
│
├── app/
│   ├── streamlit_app.py                     <-- Interactive Streamlit UI (Single/Batch Predict)
│   └── api.py                               <-- FastAPI REST server (/health, /predict, /predict/batch)
│
├── tests/
│   ├── test_data_validation.py              <-- Pytest dataset & schema unit tests
│   ├── test_feature_engineering.py          <-- Pytest feature transformation unit tests
│   ├── test_preprocessing.py                <-- Pytest pipeline & split unit tests
│   └── test_prediction.py                   <-- Pytest prediction & SHAP unit tests
│
├── Dockerfile                               <-- Multi-stage production container definition
├── .dockerignore
├── requirements.txt                         <-- Strict production package dependencies
├── README.md                                <-- Enterprise Documentation
└── LICENSE                                  <-- MIT License
```

---

## 4. Dataset & Schema Validation

The system utilizes the IBM Telco Customer Churn dataset (7,043 customer records, 21 attributes).

### Ingestion Data Validation Boundary:
- **Missing Value Anomaly Handling:** 11 raw records contained blank string spaces (`" "`) in `TotalCharges`. All 11 records corresponded strictly to `tenure == 0` (newly enrolled customers who have not completed a 30-day billing cycle). We dynamically imputed `$0.00` and cast to `float64` without dropping records.
- **Target Encoding:** Mapped `Churn` (`"Yes"` / `"No"`) into integer binary labels (`1` / `0`). Overall churn rate is **26.54%** (1,869 churners / 5,174 retained).

---

## 5. Machine Learning Pipeline

### Exploratory Data Analysis (EDA)
Statistical analysis revealed key operational churn drivers:
- **Contract Risk:** Month-to-Month contract subscribers churn at **42.71%**, compared to **2.83%** for Two-Year contracts.
- **Service Friction:** Fiber Optic subscribers churn at **41.89%** vs **18.96%** for DSL subscribers.
- **Payment Method:** Customers using manual Electronic Checks churn at **45.29%** vs **16.71%** for automatic bank transfer.
- **Support Anchor:** Customers lacking Tech Support services churn at **41.64%** vs **15.17%** for supported customers.

### Feature Engineering & Leakage Prevention
Engineered 9 high-leverage domain features in `src/features/feature_engineering.py`:
1. `tenure_group`: Lifecycle buckets (`0-12m`, `12-24m`, `24-48m`, `48-60m`, `> 60m`).
2. `total_services`: Active add-on service count ($0 \dots 9$).
3. `service_density`: `total_services / 9.0`.
4. `avg_monthly_charges`: `TotalCharges / (tenure + 1)` (prevents division by zero for `tenure=0`).
5. `charge_difference`: `MonthlyCharges - avg_monthly_charges` (detects price increases).
6. `is_month_to_month`: Binary flag ($1/0$).
7. `is_electronic_check`: Binary flag ($1/0$).
8. `is_fiber_optic`: Binary flag ($1/0$).
9. `has_security_or_support`: Retention anchor protection bundle flag ($1/0$).

*Leakage Prevention Guarantee:* All engineered features rely strictly on row-wise deterministic math. No cross-sectional dataset statistics (mean/std across rows) are used prior to pipeline splitting.

### Scikit-Learn ColumnTransformer Pipeline
`src/data/preprocess_pipeline.py` implements a leak-free transformation pipeline:
- **Numerical Features (7):** `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`
- **Categorical Features (21):** `SimpleImputer(strategy='most_frequent')` $\rightarrow$ `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`
- **Data Splitting:** 80% Training ($N=5,634$) and 20% Testing ($N=1,409$) using `stratify=y` (preserving exact **26.54% churn rate** in both splits).
- Total encoded dimensions: **63 features**.

### Candidate Model Comparison
Evaluated candidate models on the held-out test set ($N=1,409$) at default $0.50$ decision threshold:

| Candidate Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | False Negatives (Missed Churners) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier (Tuned)** 🏆 | **0.7630** | **0.5361** | **0.7941** | **0.6401** | **0.8484** | **0.6597** | **77** |
| **Logistic Regression (Baseline)** | 0.7445 | 0.5122 | 0.7861 | 0.6203 | 0.8458 | 0.6574 | 80 |
| **Random Forest Classifier** | 0.7637 | 0.5414 | 0.7166 | 0.6168 | 0.8384 | 0.6496 | 106 |

### Class Imbalance Handling
- **XGBoost:** `scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train) ≈ 2.768`. Penalizes missed churners ~2.77x more during gradient optimization.
- **Logistic Regression:** `class_weight='balanced'`.

### Decision Threshold Optimization
Evaluated probability decision thresholds from $0.20$ to $0.60$:
- Selected Optimal Threshold: **$0.50$** (F1 Score: **0.6401**, Recall: **79.41%**, PR-AUC: **0.6597**).

### SHAP Local & Global Explainability
`src/explainability/shap_explainer.py` uses `shap.TreeExplainer` to compute exact additive feature attributions for every prediction:
$$\text{f}(x) = \text{base\_value} + \sum_{i=1}^{M} \phi_i$$

---

## 6. Business Insights & Retention Playbook

| Risk Factor Identified | Trigger Condition | Automated Retention Playbook |
| :--- | :--- | :--- |
| **Month-to-Month Risk** | `Contract == 'Month-to-month'` | Offer 15% discount on converting to 1-Year or 2-Year annual contract. |
| **No Protection Bundle** | `OnlineSecurity == 'No'` & `TechSupport == 'No'` | Offer 3-month free trial of Tech Support & Security Bundle. |
| **Price Hike Sensitivity** | `charge_difference > 15.0` | Propose optimized service tier to lower monthly bill. |
| **Manual Check Payment** | `PaymentMethod == 'Electronic check'` | Incentivize auto-pay enrollment with $5 monthly bill credit. |

---

## 7. Application UI & REST API

### Streamlit Web Dashboard (`app/streamlit_app.py`)
- **Executive Dashboard:** Overall KPI metrics, model comparison table, business insights.
- **Single Predictor:** Input form across Demographics, Account, Services, Billing. Outputs Churn Probability gauge, Risk Level badge, SHAP Top Risk Drivers, and Retention Playbook.
- **Batch CSV Predictor:** Upload bulk customer CSV, run inference, display risk distribution cards, and download scored CSV.
- **Architecture Info:** Live view of `model_metadata.json`.

### FastAPI REST Server (`app/api.py`)
- `GET /health` $\rightarrow$ Health status check
- `POST /predict` $\rightarrow$ Single customer prediction with SHAP explanations
- `POST /predict/batch` $\rightarrow$ Bulk array customer prediction

---

## 8. Installation & Local Execution

### Prerequisites
- Python 3.11+
- Virtual Environment (`venv`)

### Step-by-Step Setup:
```bash
# 1. Clone repository
git clone https://github.com/salmon-mohanrajan/Customer-Churn-Prediction.git
cd "Customer Churn Prediction"

# 2. Create and activate virtual environment
python -m venv venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Ingest raw data & train production model
python -m src.data.load_data
python -m src.data.preprocess
python -m src.features.feature_engineering
python -m src.data.preprocess_pipeline
python -m src.models.train

# 5. Launch Streamlit Web Application
streamlit run app/streamlit_app.py

# 6. Launch FastAPI REST Server (Optional)
uvicorn app.api:app --reload --port 8000
```

---

## 9. Docker Containerization

### Build and Run with Docker:
```bash
# Build Docker image
docker build -t customer-churn-app .

# Run container
docker run -d -p 8501:8501 --name churn-container customer-churn-app
```
Access application at `http://localhost:8501`.

---

## 10. Automated Testing

Run complete pytest unit test suite:
```bash
python -m pytest
```

### Test Suite Output:
```text
============================= test session starts =============================
collected 17 items

tests\test_data_validation.py .....                                      [ 29%]
tests\test_feature_engineering.py .....                                  [ 58%]
tests\test_prediction.py ...                                             [ 76%]
tests\test_preprocessing.py ....                                         [100%]

======================= 17 passed in 6.15s ========================
```

---

