import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is in sys.path when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.utils.config import PROCESSED_DATA_FILE, TARGET_COL, BASE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Output directory for saved EDA plots
FIGURES_DIR = BASE_DIR / "notebooks" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Modern plotting styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16
})


def load_cleaned_data(filepath: Path = PROCESSED_DATA_FILE) -> pd.DataFrame:
    """Loads cleaned dataset from processed directory."""
    if not filepath.exists():
        raise FileNotFoundError(f"Cleaned data file not found at {filepath}. Please run Phase 2 first.")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded processed dataset shape: {df.shape}")
    return df


def generate_target_distribution_plot(df: pd.DataFrame) -> dict:
    """Plots and analyzes overall target class churn distribution."""
    churn_counts = df[TARGET_COL].value_counts()
    churn_pcts = df[TARGET_COL].value_counts(normalize=True) * 100
    
    fig, ax = plt.subplots(figsize=(7, 5))
    palette = ["#2b5c8f", "#d95f02"]
    bars = ax.bar(["Retained (0)", "Churned (1)"], churn_counts.values, color=palette, width=0.5, edgecolor="black", alpha=0.85)
    
    for bar, count, pct in zip(bars, churn_counts.values, churn_pcts.values):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 100, f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")

    ax.set_title("Customer Churn Class Distribution (Target Variable)", pad=15)
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, max(churn_counts.values) * 1.2)
    plt.tight_layout()
    
    save_path = FIGURES_DIR / "target_distribution.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved target distribution plot to {save_path}")
    
    return {"retained": int(churn_counts[0]), "churned": int(churn_counts[1]), "churn_rate_pct": float(churn_pcts[1])}


def generate_numerical_distributions_plot(df: pd.DataFrame):
    """Generates distribution plots for numerical features broken down by churn status."""
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    palette = {0: "#2b5c8f", 1: "#d95f02"}
    
    for i, col in enumerate(num_cols):
        sns.kdeplot(data=df, x=col, hue=TARGET_COL, palette=palette, common_norm=False, fill=True, alpha=0.4, ax=axes[i])
        axes[i].set_title(f"Distribution of {col} by Churn Status")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Density")
        
    plt.tight_layout()
    save_path = FIGURES_DIR / "numerical_distributions.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved numerical distributions plot to {save_path}")


def generate_categorical_churn_plot(df: pd.DataFrame):
    """Analyzes churn rates across key categorical attributes."""
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "SeniorCitizen"]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    
    for i, col in enumerate(cat_cols):
        churn_rates = df.groupby(col)[TARGET_COL].mean().reset_index()
        churn_rates[TARGET_COL] = churn_rates[TARGET_COL] * 100
        churn_rates = churn_rates.sort_values(by=TARGET_COL, ascending=False)
        
        bars = sns.barplot(data=churn_rates, x=col, y=TARGET_COL, hue=col, legend=False, ax=axes[i], palette="Oranges_r", edgecolor="black")
        axes[i].set_title(f"Churn Rate by {col}", pad=10)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Churn Rate (%)")
        axes[i].set_ylim(0, 60)
        axes[i].tick_params(axis='x', rotation=25)
        
        for bar in bars.patches:
            height = bar.get_height()
            if height > 0:
                axes[i].text(bar.get_x() + bar.get_width()/2, height + 1.5, f"{height:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
                
    plt.tight_layout()
    save_path = FIGURES_DIR / "categorical_churn_rates.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved categorical churn rates plot to {save_path}")


def compute_key_business_insights(df: pd.DataFrame) -> dict:
    """Computes specific statistical churn rates to formulate data-driven business insights."""
    insights = {}
    
    # Contract insight
    contract_churn = (df.groupby("Contract")[TARGET_COL].mean() * 100).to_dict()
    insights["contract_churn_rate"] = {k: round(v, 2) for k, v in contract_churn.items()}
    
    # Internet Service insight
    internet_churn = (df.groupby("InternetService")[TARGET_COL].mean() * 100).to_dict()
    insights["internet_churn_rate"] = {k: round(v, 2) for k, v in internet_churn.items()}

    # Payment Method insight
    payment_churn = (df.groupby("PaymentMethod")[TARGET_COL].mean() * 100).to_dict()
    insights["payment_churn_rate"] = {k: round(v, 2) for k, v in payment_churn.items()}

    # Tenure insight (New vs Long-term)
    new_customers_churn = df[df["tenure"] <= 12][TARGET_COL].mean() * 100
    longterm_customers_churn = df[df["tenure"] > 48][TARGET_COL].mean() * 100
    insights["tenure_churn_rate"] = {
        "1_year_or_less": round(new_customers_churn, 2),
        "greater_than_4_years": round(longterm_customers_churn, 2)
    }

    # Technical Support insight
    support_churn = (df.groupby("TechSupport")[TARGET_COL].mean() * 100).to_dict()
    insights["tech_support_churn_rate"] = {k: round(v, 2) for k, v in support_churn.items()}

    return insights


if __name__ == "__main__":
    logger.info("--- Executing Phase 3: Exploratory Data Analysis ---")
    df = load_cleaned_data()
    
    target_stats = generate_target_distribution_plot(df)
    generate_numerical_distributions_plot(df)
    generate_categorical_churn_plot(df)
    insights = compute_key_business_insights(df)
    
    print("\n" + "="*60)
    print("         EXPLORATORY DATA ANALYSIS (EDA) REPORT")
    print("="*60)
    print(f"Target Class Summary : {target_stats['retained']} Retained | {target_stats['churned']} Churned")
    print(f"Overall Churn Rate   : {target_stats['churn_rate_pct']:.2f}%\n")
    print("KEY STATISTICAL FINDINGS & BUSINESS INSIGHTS:")
    print("-" * 60)
    print(f"1. Contract Risk      : Month-to-month ({insights['contract_churn_rate']['Month-to-month']}%) vs Two year ({insights['contract_churn_rate']['Two year']}%)")
    print(f"2. Internet Service   : Fiber Optic ({insights['internet_churn_rate']['Fiber optic']}%) vs DSL ({insights['internet_churn_rate']['DSL']}%)")
    print(f"3. Payment Risk       : Electronic Check ({insights['payment_churn_rate']['Electronic check']}%) vs Automatic Bank Transfer ({insights['payment_churn_rate']['Bank transfer (automatic)']}%)")
    print(f"4. Customer Tenure    : <= 12 Months ({insights['tenure_churn_rate']['1_year_or_less']}%) vs > 48 Months ({insights['tenure_churn_rate']['greater_than_4_years']}%)")
    print(f"5. Technical Support  : No Support ({insights['tech_support_churn_rate']['No']}%) vs Has Support ({insights['tech_support_churn_rate']['Yes']}%)")
    print("="*60 + "\n")
