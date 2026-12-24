import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================

file_path = "data/processed/telco_customer_churn_cleaned.csv"

df = pd.read_csv(file_path)

print("=" * 70)
print("ADVANCED CUSTOMER CHURN & REVENUE ANALYSIS")
print("=" * 70)


# ==========================================
# 2. TENURE SEGMENTS
# ==========================================

df["TenureSegment"] = pd.cut(
    df["tenure"],
    bins=[-1, 6, 12, 24, 48, 72],
    labels=[
        "0-6 Months",
        "7-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

tenure_analysis = (
    df.groupby("TenureSegment", observed=False)
    .agg(
        Customers=("customerID", "count"),
        Churned=("Churn", lambda x: (x == "Yes").sum()),
        MonthlyRevenue=("MonthlyCharges", "sum")
    )
)

tenure_analysis["ChurnRate"] = (
    tenure_analysis["Churned"]
    / tenure_analysis["Customers"]
    * 100
)

tenure_analysis["RevenueAtRisk"] = (
    df[df["Churn"] == "Yes"]
    .groupby("TenureSegment", observed=False)["MonthlyCharges"]
    .sum()
)

tenure_analysis["RevenueAtRisk"] = (
    tenure_analysis["RevenueAtRisk"]
    .fillna(0)
)

print("\nTENURE SEGMENT ANALYSIS")
print("-" * 70)
print(tenure_analysis.round(2))


# ==========================================
# 3. MONTHLY CHARGE SEGMENTS
# ==========================================

df["MonthlyChargeSegment"] = pd.cut(
    df["MonthlyCharges"],
    bins=[0, 40, 70, float("inf")],
    labels=[
        "Low ($0-$40)",
        "Medium ($40-$70)",
        "High ($70+)"
    ]
)

charge_analysis = (
    df.groupby("MonthlyChargeSegment", observed=False)
    .agg(
        Customers=("customerID", "count"),
        Churned=("Churn", lambda x: (x == "Yes").sum()),
        MonthlyRevenue=("MonthlyCharges", "sum")
    )
)

charge_analysis["ChurnRate"] = (
    charge_analysis["Churned"]
    / charge_analysis["Customers"]
    * 100
)

charge_analysis["RevenueAtRisk"] = (
    df[df["Churn"] == "Yes"]
    .groupby("MonthlyChargeSegment", observed=False)["MonthlyCharges"]
    .sum()
)

charge_analysis["RevenueAtRisk"] = (
    charge_analysis["RevenueAtRisk"]
    .fillna(0)
)

print("\nMONTHLY CHARGE SEGMENT ANALYSIS")
print("-" * 70)
print(charge_analysis.round(2))


# ==========================================
# 4. CONTRACT + TENURE ANALYSIS
# ==========================================

contract_tenure = (
    df.groupby(
        ["Contract", "TenureSegment"],
        observed=False
    )
    .agg(
        Customers=("customerID", "count"),
        Churned=("Churn", lambda x: (x == "Yes").sum())
    )
)

contract_tenure["ChurnRate"] = (
    contract_tenure["Churned"]
    / contract_tenure["Customers"]
    * 100
)

print("\nCONTRACT + TENURE ANALYSIS")
print("-" * 70)
print(contract_tenure.round(2))


# ==========================================
# 5. INTERNET SERVICE + CONTRACT
# ==========================================

internet_contract = pd.crosstab(
    [df["InternetService"], df["Contract"]],
    df["Churn"],
    normalize="index"
) * 100

print("\nINTERNET SERVICE + CONTRACT CHURN")
print("-" * 70)
print(internet_contract.round(2))


# ==========================================
# 6. SUPPORT SERVICES
# ==========================================

support_columns = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport"
]

print("\nSUPPORT SERVICE CHURN ANALYSIS")
print("-" * 70)

for column in support_columns:

    analysis = pd.crosstab(
        df[column],
        df["Churn"],
        normalize="index"
    ) * 100

    print(f"\n{column}")
    print(analysis.round(2))


# ==========================================
# 7. REVENUE AT RISK BY CONTRACT
# ==========================================

revenue_risk_contract = (
    df[df["Churn"] == "Yes"]
    .groupby("Contract")["MonthlyCharges"]
    .agg(
        ChurnedCustomers="count",
        MonthlyRevenueAtRisk="sum"
    )
)

print("\nREVENUE AT RISK BY CONTRACT")
print("-" * 70)
print(revenue_risk_contract.round(2))


# ==========================================
# 8. REVENUE AT RISK BY INTERNET SERVICE
# ==========================================

revenue_risk_internet = (
    df[df["Churn"] == "Yes"]
    .groupby("InternetService")["MonthlyCharges"]
    .agg(
        ChurnedCustomers="count",
        MonthlyRevenueAtRisk="sum"
    )
)

print("\nREVENUE AT RISK BY INTERNET SERVICE")
print("-" * 70)
print(revenue_risk_internet.round(2))


# ==========================================
# 9. CUSTOMER RISK SEGMENT
# ==========================================

# Analytical segmentation based on observed characteristics.
# This is NOT a machine-learning prediction.

conditions = [
    (
        (df["tenure"] <= 12)
        & (df["MonthlyCharges"] >= 70)
        & (df["Contract"] == "Month-to-month")
    ),
    (
        (df["tenure"] <= 24)
        & (df["MonthlyCharges"] >= 70)
    )
]

choices = [
    "High Risk Segment",
    "Medium Risk Segment"
]

df["RiskSegment"] = np.select(
    conditions,
    choices,
    default="Lower Risk Segment"
)

risk_analysis = (
    df.groupby("RiskSegment")
    .agg(
        Customers=("customerID", "count"),
        Churned=("Churn", lambda x: (x == "Yes").sum()),
        MonthlyRevenue=("MonthlyCharges", "sum")
    )
)

risk_analysis["ChurnRate"] = (
    risk_analysis["Churned"]
    / risk_analysis["Customers"]
    * 100
)

risk_analysis["RevenueAtRisk"] = (
    df[df["Churn"] == "Yes"]
    .groupby("RiskSegment")["MonthlyCharges"]
    .sum()
)

risk_analysis["RevenueAtRisk"] = (
    risk_analysis["RevenueAtRisk"]
    .fillna(0)
)

print("\nCUSTOMER RISK SEGMENTATION")
print("-" * 70)
print(risk_analysis.round(2))


# ==========================================
# 10. VISUALIZATION DIRECTORY
# ==========================================

output_directory = "reports/figures"

os.makedirs(output_directory, exist_ok=True)


# ==========================================
# 11. TENURE SEGMENT CHURN
# ==========================================

tenure_plot = (
    df.groupby("TenureSegment", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=tenure_plot,
    x="TenureSegment",
    y="ChurnRate"
)

plt.title("Churn Rate by Tenure Segment")
plt.xlabel("Tenure Segment")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/churn_by_tenure_segment.png",
    dpi=300
)

plt.show()


# ==========================================
# 12. MONTHLY CHARGE SEGMENT CHURN
# ==========================================

charge_plot = (
    df.groupby(
        "MonthlyChargeSegment",
        observed=False
    )["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=charge_plot,
    x="MonthlyChargeSegment",
    y="ChurnRate"
)

plt.title("Churn Rate by Monthly Charge Segment")
plt.xlabel("Monthly Charge Segment")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/churn_by_charge_segment.png",
    dpi=300
)

plt.show()


# ==========================================
# 13. CONTRACT + TENURE HEATMAP
# ==========================================

heatmap_data = contract_tenure["ChurnRate"].unstack()

plt.figure(figsize=(10, 6))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".1f"
)

plt.title("Churn Rate by Contract and Tenure")
plt.xlabel("Tenure Segment")
plt.ylabel("Contract")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/contract_tenure_heatmap.png",
    dpi=300
)

plt.show()


# ==========================================
# 14. RISK SEGMENT
# ==========================================

risk_plot = (
    df.groupby("RiskSegment")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .reset_index(name="ChurnRate")
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=risk_plot,
    x="RiskSegment",
    y="ChurnRate"
)

plt.title("Churn Rate by Analytical Risk Segment")
plt.xlabel("Risk Segment")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/risk_segment_churn.png",
    dpi=300
)

plt.show()


# ==========================================
# 15. SAVE ANALYTICAL DATA
# ==========================================

os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/customer_churn_analysis_ready.csv",
    index=False
)


# ==========================================
# END
# ==========================================

print("\n" + "=" * 70)
print("ADVANCED EDA COMPLETED")
print("=" * 70)

print("\nAnalysis-ready dataset saved to:")
print("data/processed/customer_churn_analysis_ready.csv")

print("\nCharts saved to:")
print("reports/figures/")