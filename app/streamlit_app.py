import sys
from pathlib import Path
import json
import pandas as pd
import streamlit as st

# Ensure project root is in sys.path when running via streamlit run app/streamlit_app.py
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models.predict import get_production_artifacts, predict_single_customer, predict_batch_dataframe
from src.utils.config import METADATA_FILE

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.3rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.1rem; color: #4B5563; margin-bottom: 2rem; }
    .metric-card { background-color: #F3F4F6; padding: 1.2rem; border-radius: 10px; border-left: 5px solid #2563EB; }
    .high-risk { background-color: #FEE2E2; border-left: 6px solid #DC2626; padding: 1rem; border-radius: 8px; }
    .medium-risk { background-color: #FEF3C7; border-left: 6px solid #D97706; padding: 1rem; border-radius: 8px; }
    .low-risk { background-color: #D1FAE5; border-left: 6px solid #059669; padding: 1rem; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_metadata():
    with open(METADATA_FILE, "r") as f:
        return json.load(f)


def render_sidebar():
    st.sidebar.image("https://img.icons8.com/color/96/000000/line-chart.png", width=70)
    st.sidebar.title("Navigation Menu")
    page = st.sidebar.radio(
        "Select Page:",
        ["📊 Dashboard & Metrics", "🔮 Single Customer Predictor", "📁 Batch CSV Prediction", "ℹ️ Model Architecture & Info"]
    )
    st.sidebar.markdown("---")
    st.sidebar.info("💡 **Enterprise Churn Intelligence System**\nBuilt with XGBoost, SHAP & Scikit-Learn Pipeline.")
    return page


def render_dashboard(meta):
    st.markdown("<div class='main-title'>📊 Executive Churn Intelligence Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Production Model Performance & Historical Dataset Insights</div>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Production Model", "XGBoost Tuned")
    with col2:
        st.metric("ROC-AUC Score", f"{meta['metrics']['roc_auc']:.4f}")
    with col3:
        st.metric("PR-AUC Score", f"{meta['metrics']['pr_auc']:.4f}")
    with col4:
        st.metric("Recall (Churners Caught)", f"{meta['metrics']['recall']*100:.1f}%")
        
    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("🎯 Model Performance Metrics Summary")
        metrics_df = pd.DataFrame([{
            "Metric": "ROC-AUC", "Value": meta["metrics"]["roc_auc"]
        }, {
            "Metric": "PR-AUC", "Value": meta["metrics"]["pr_auc"]
        }, {
            "Metric": "Recall", "Value": meta["metrics"]["recall"]
        }, {
            "Metric": "F1-Score", "Value": meta["metrics"]["f1_score"]
        }, {
            "Metric": "Precision", "Value": meta["metrics"]["precision"]
        }, {
            "Metric": "Accuracy", "Value": meta["metrics"]["accuracy"]
        }])
        st.dataframe(metrics_df, use_container_width=True)
        
    with col_right:
        st.subheader("💡 Key Business Insights Discovered")
        st.markdown("""
        * **Contract Type:** Month-to-Month customers exhibit **42.7% churn** vs **2.8%** for Two-Year contracts.
        * **Internet Service:** Fiber Optic subscribers churn at **41.9%** (pricing/service friction).
        * **Payment Friction:** Electronic check payment method churns at **45.3%** vs **16.7%** for Auto-Bank Transfer.
        * **Tenure Vulnerability:** 1st year customers exhibit **47.4% churn** vs **9.5%** for > 4 years tenure.
        """)


def render_single_prediction():
    st.markdown("<div class='main-title'>🔮 Single Customer Churn Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Input Customer Attributes to Estimate Churn Probability & SHAP Drivers</div>", unsafe_allow_html=True)
    
    with st.form("single_predict_form"):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            
        with col2:
            st.subheader("Account Details")
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=6)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            
        with col3:
            st.subheader("Services Subscribed")
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            
        with col4:
            st.subheader("Additional & Billing")
            device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=85.0)
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=510.0)
            
        submitted = st.form_submit_button("🚀 Run Churn Prediction")
        
    if submitted:
        cust_dict = {
            "customerID": "SINGLE-INPUT",
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": "No"
        }
        
        res = predict_single_customer(cust_dict)
        
        st.markdown("---")
        st.subheader("🎯 Prediction & Explainability Output")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Churn Probability", f"{res['churn_probability_percent']}%")
        with c2:
            st.metric("Risk Level", res['risk_level'])
        with c3:
            st.metric("Predicted Outcome", "CHURN (1)" if res['prediction'] == 1 else "RETAINED (0)")
            
        if res['risk_level'] == "HIGH":
            st.markdown(f"<div class='high-risk'>🚨 <b>HIGH CHURN RISK DETECTED ({res['churn_probability_percent']}%)</b><br>Immediate retention intervention required.</div>", unsafe_allow_html=True)
        elif res['risk_level'] == "MEDIUM":
            st.markdown(f"<div class='medium-risk'>⚠️ <b>MEDIUM CHURN RISK ({res['churn_probability_percent']}%)</b><br>Monitor customer engagement closely.</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='low-risk'>✅ <b>LOW CHURN RISK ({res['churn_probability_percent']}%)</b><br>Customer demonstrates strong loyalty signals.</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_drv, col_rec = st.columns(2)
        
        with col_drv:
            st.subheader("🔍 Top Drivers Pushing Towards Churn")
            for drv in res["top_risk_drivers"]:
                st.write(f"• **{drv['feature_description']}** (SHAP Impact: `+{drv['shap_value']:.4f}`)")
                
        with col_rec:
            st.subheader("💡 Recommended Retention Actions")
            for rec in res["retention_recommendations"]:
                st.info(f"👉 {rec}")


def render_batch_prediction():
    st.markdown("<div class='main-title'>📁 Bulk Batch CSV Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Upload customer dataset CSV file for automated batch inference</div>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload Raw Customer CSV Dataset", type=["csv"])
    if uploaded_file is not None:
        try:
            df_in = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded {len(df_in)} customer records.")
            st.dataframe(df_in.head(3))
            
            if st.button("⚡ Run Batch Churn Predictions"):
                with st.spinner("Processing batch predictions..."):
                    df_res = predict_batch_dataframe(df_in)
                    
                st.markdown("---")
                st.subheader("📊 Batch Inference Results Summary")
                
                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    st.metric("Total Customers Evaluated", len(df_res))
                with b2:
                    st.metric("High Risk Customers", (df_res["RiskLevel"] == "High").sum())
                with b3:
                    st.metric("Medium Risk Customers", (df_res["RiskLevel"] == "Medium").sum())
                with b4:
                    st.metric("Low Risk Customers", (df_res["RiskLevel"] == "Low").sum())
                    
                st.dataframe(df_res[["customerID", "ChurnProbability", "RiskLevel", "ChurnPrediction"] + [c for c in df_res.columns if c not in ["customerID", "ChurnProbability", "RiskLevel", "ChurnPrediction"]]], use_container_width=True)
                
                csv_bytes = df_res.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Complete Churn Predictions CSV",
                    data=csv_bytes,
                    file_name="customer_churn_predictions.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error processing CSV file: {e}")


def render_model_info(meta):
    st.markdown("<div class='main-title'>ℹ️ Model Architecture & Artifact Metadata</div>", unsafe_allow_html=True)
    st.json(meta)


def main():
    meta = load_metadata()
    page = render_sidebar()
    
    if "Dashboard" in page:
        render_dashboard(meta)
    elif "Single" in page:
        render_single_prediction()
    elif "Batch" in page:
        render_batch_prediction()
    elif "Architecture" in page:
        render_model_info(meta)


if __name__ == "__main__":
    main()
