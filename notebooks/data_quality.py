import pandas as pd
import os

# ==========================================
# 1. LOAD RAW DATA
# ==========================================

input_file = "data/raw/telco_customer_churn.csv"

df = pd.read_csv(input_file)

print("=" * 60)
print("STARTING DATA CLEANING")
print("=" * 60)

print("Original shape:", df.shape)


# ==========================================
# 2. REMOVE EXTRA SPACES FROM COLUMN NAMES
# ==========================================

df.columns = df.columns.str.strip()


# ==========================================
# 3. REMOVE EXTRA SPACES FROM TEXT COLUMNS
# ==========================================

text_columns = df.select_dtypes(include="str").columns

for column in text_columns:
    df[column] = df[column].str.strip()


# ==========================================
# 4. CONVERT TOTALCHARGES TO NUMERIC
# ==========================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nTotalCharges converted to numeric.")
print("TotalCharges data type:", df["TotalCharges"].dtype)


# ==========================================
# 5. CHECK MISSING VALUES
# ==========================================

print("\nMissing values after conversion:")
print(df.isnull().sum()[df.isnull().sum() > 0])


# ==========================================
# 6. HANDLE MISSING TOTALCHARGES
# ==========================================

missing_total_charges = df["TotalCharges"].isnull().sum()

print("\nMissing TotalCharges:", missing_total_charges)

# Customers with tenure = 0 have no accumulated charges yet.
# Therefore, their TotalCharges is set to 0.

df.loc[
    (df["TotalCharges"].isnull()) & (df["tenure"] == 0),
    "TotalCharges"
] = 0


# ==========================================
# 7. CHECK FOR REMAINING MISSING VALUES
# ==========================================

remaining_missing = df.isnull().sum().sum()

print("\nRemaining missing values:", remaining_missing)


# ==========================================
# 8. CHECK DUPLICATES
# ==========================================

duplicates = df.duplicated().sum()

print("Duplicate rows:", duplicates)


# ==========================================
# 9. CHECK DUPLICATE CUSTOMER IDs
# ==========================================

duplicate_customers = df["customerID"].duplicated().sum()

print("Duplicate customer IDs:", duplicate_customers)


# ==========================================
# 10. SAVE CLEANED DATASET
# ==========================================

output_directory = "data/processed"

os.makedirs(output_directory, exist_ok=True)

output_file = (
    "data/processed/"
    "telco_customer_churn_cleaned.csv"
)

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8"
)


# ==========================================
# 11. FINAL VALIDATION
# ==========================================

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED")
print("=" * 60)

print("Final shape:", df.shape)

print("\nFinal data types:")
print(df.dtypes)

print("\nFinal missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nCleaned dataset saved to:")
print(output_file)