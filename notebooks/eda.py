import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================

file_path = "data/processed/telco_customer_churn_cleaned.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("Dataset shape:", df.shape)


# ==========================================
# 2. BASIC BUSINESS METRICS
# ==========================================

total_customers = len(df)

churned_customers = (df["Churn"] == "Yes").sum()

retained_customers = (df["Churn"] == "No").sum()

churn_rate = churned_customers / total_customers * 100

total_monthly_revenue = df["MonthlyCharges"].sum()

total_revenue_from_churned = df.loc[
    df["Churn"] == "Yes",
    "MonthlyCharges"
].sum()


print("\nBUSINESS OVERVIEW")
print("-" * 60)

print("Total customers:", total_customers)
print("Churned customers:", churned_customers)
print("Retained customers:", retained_customers)
print(f"Churn rate: {churn_rate:.2f}%")
print(f"Total monthly charges: ${total_monthly_revenue:,.2f}")
print(
    f"Monthly charges from churned customers: "
    f"${total_revenue_from_churned:,.2f}"
)


# ==========================================
# 3. CHURN DISTRIBUTION
# ==========================================

print("\nCHURN DISTRIBUTION")
print("-" * 60)

print(df["Churn"].value_counts())

print(
    df["Churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ==========================================
# 4. CHURN BY CONTRACT
# ==========================================

print("\nCHURN BY CONTRACT")
print("-" * 60)

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_churn.round(2))


# ==========================================
# 5. CHURN BY INTERNET SERVICE
# ==========================================

print("\nCHURN BY INTERNET SERVICE")
print("-" * 60)

internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(internet_churn.round(2))


# ==========================================
# 6. CHURN BY PAYMENT METHOD
# ==========================================

print("\nCHURN BY PAYMENT METHOD")
print("-" * 60)

payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print(payment_churn.round(2))


# ==========================================
# 7. CHURN BY GENDER
# ==========================================

print("\nCHURN BY GENDER")
print("-" * 60)

gender_churn = pd.crosstab(
    df["gender"],
    df["Churn"],
    normalize="index"
) * 100

print(gender_churn.round(2))


# ==========================================
# 8. CHURN BY SENIOR CITIZEN
# ==========================================

print("\nCHURN BY SENIOR CITIZEN")
print("-" * 60)

senior_churn = pd.crosstab(
    df["SeniorCitizen"],
    df["Churn"],
    normalize="index"
) * 100

print(senior_churn.round(2))


# ==========================================
# 9. TENURE ANALYSIS
# ==========================================

print("\nTENURE ANALYSIS")
print("-" * 60)

print(
    df.groupby("Churn")["tenure"]
    .agg(["mean", "median", "min", "max"])
    .round(2)
)


# ==========================================
# 10. MONTHLY CHARGES ANALYSIS
# ==========================================

print("\nMONTHLY CHARGES ANALYSIS")
print("-" * 60)

print(
    df.groupby("Churn")["MonthlyCharges"]
    .agg(["mean", "median", "min", "max"])
    .round(2)
)


# ==========================================
# 11. TOTAL CHARGES ANALYSIS
# ==========================================

print("\nTOTAL CHARGES ANALYSIS")
print("-" * 60)

print(
    df.groupby("Churn")["TotalCharges"]
    .agg(["mean", "median", "min", "max"])
    .round(2)
)


# ==========================================
# 12. CREATE VISUALIZATION FOLDER
# ==========================================

output_directory = "reports/figures"

os.makedirs(output_directory, exist_ok=True)


# ==========================================
# 13. CHURN COUNT CHART
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/churn_distribution.png",
    dpi=300
)

plt.show()


# ==========================================
# 14. CHURN BY CONTRACT
# ==========================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    f"{output_directory}/churn_by_contract.png",
    dpi=300
)

plt.show()


# ==========================================
# 15. MONTHLY CHARGES VS CHURN
# ==========================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges by Churn Status")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/monthly_charges_vs_churn.png",
    dpi=300
)

plt.show()


# ==========================================
# 16. TENURE VS CHURN
# ==========================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)

plt.title("Tenure by Churn Status")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/tenure_vs_churn.png",
    dpi=300
)

plt.show()


# ==========================================
# 17. PAYMENT METHOD VS CHURN
# ==========================================

plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    x="PaymentMethod",
    hue="Churn"
)

plt.title("Customer Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    f"{output_directory}/churn_by_payment_method.png",
    dpi=300
)

plt.show()


# ==========================================
# 18. INTERNET SERVICE VS CHURN
# ==========================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="InternetService",
    hue="Churn"
)

plt.title("Customer Churn by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    f"{output_directory}/churn_by_internet_service.png",
    dpi=300
)

plt.show()


# ==========================================
# END
# ==========================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nCharts saved in:")
print("reports/figures/")