
import pandas as pd
import os

# STEP 1: Load original dataset
df = pd.read_csv(
    "data/dataset_project.csv",
    dtype={"cust_number": "string"}
)

print("Original dataset:", df.shape)

# STEP 2: Remove exact duplicate records
df = df.drop_duplicates().copy()

# STEP 3: Convert date columns
df["posting_date"] = pd.to_datetime(
    df["posting_date"], errors="coerce"
)

df["clear_date"] = pd.to_datetime(
    df["clear_date"], errors="coerce"
)

df["due_in_date"] = pd.to_datetime(
    df["due_in_date"].astype("Int64").astype("string"),
    format="%Y%m%d",
    errors="coerce"
)

# STEP 4: Remove records with invalid essential dates
df = df.dropna(
    subset=["posting_date", "due_in_date"]
).copy()

# STEP 5: Calculate days allowed for payment
df["days_to_due"] = (
    df["due_in_date"] - df["posting_date"]
).dt.days

# STEP 6: Extract posting date features
df["posting_month"] = df["posting_date"].dt.month
df["posting_weekday"] = df["posting_date"].dt.dayofweek

# STEP 7: Separate paid and open invoices
paid = df[df["isOpen"] == 0].copy()
open_invoices = df[df["isOpen"] == 1].copy()

# STEP 8: Calculate payment delay for paid invoices
paid["delay_days"] = (
    paid["clear_date"] - paid["due_in_date"]
).dt.days

# STEP 9: Create our prediction target
paid["late_payment"] = (
    paid["delay_days"] > 0
).astype(int)

# STEP 10: Remove records with invalid payment outcomes
paid = paid.dropna(
    subset=["clear_date", "delay_days"]
).copy()

# STEP 11: Select useful initial features
features = [
    "cust_number",
    "posting_date",
    "total_open_amount",
    "invoice_currency",
    "cust_payment_terms",
    "days_to_due",
    "posting_month",
    "posting_weekday"
]
# Keep customer ID for historical analysis,
# but don't use it as a direct numeric feature.

paid_features = paid[features + ["late_payment"]].copy()
open_features = open_invoices[features].copy()

# STEP 12: Save processed datasets
os.makedirs("data/processed", exist_ok=True)

paid_features.to_csv(
    "data/processed/paid_invoices.csv",
    index=False
)

open_features.to_csv(
    "data/processed/open_invoices.csv",
    index=False
)

# STEP 13: Display results
print("\nFEATURE ENGINEERING COMPLETED!")

print("\nPAID INVOICES:")
print(paid_features.shape)

print("\nOPEN INVOICES:")
print(open_features.shape)

print("\nLATE PAYMENT DISTRIBUTION:")
print(paid_features["late_payment"].value_counts())

print("\nFEATURE COLUMNS:")
print(paid_features.columns.tolist())

print("\nFILES SAVED SUCCESSFULLY!")
