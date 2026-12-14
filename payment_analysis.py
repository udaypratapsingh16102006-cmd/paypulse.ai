
import pandas as pd

df = pd.read_csv("data/dataset_project.csv")

# STEP 1: Convert date columns into proper date format

df["clear_date"] = pd.to_datetime(
    df["clear_date"], errors="coerce"
)

df["posting_date"] = pd.to_datetime(
    df["posting_date"], errors="coerce"
)

# Convert numeric YYYYMMDD dates into proper dates
for col in ["due_in_date", "baseline_create_date"]:
    date_string = (
        df[col].astype("Int64").astype("string")
    )
    df[col] = pd.to_datetime(
        date_string, format="%Y%m%d", errors="coerce"
    )

# STEP 2: Select only closed invoices
paid = df[df["isOpen"] == 0].copy()

# STEP 3: Calculate payment delay
paid["delay_days"] = (
    paid["clear_date"] - paid["due_in_date"]
).dt.days

# STEP 4: Classify payment behaviour
paid["late_payment"] = (
    paid["delay_days"] > 0
).astype(int)

# STEP 5: Display results
print("\nTOTAL CLOSED INVOICES:")
print(len(paid))

print("\nPAYMENT DELAY SUMMARY:")
print(paid["delay_days"].describe())

print("\nPAYMENT CLASSIFICATION:")
print(paid["late_payment"].value_counts())

print("\nLATE PAYMENT PERCENTAGE:")
print(round(paid["late_payment"].mean() * 100, 2), "%")

print("\nON-TIME PAYMENT PERCENTAGE:")
print(round((paid["late_payment"] == 0).mean() * 100, 2), "%")

print("\nMISSING PAYMENT DELAYS:")
print(paid["delay_days"].isnull().sum())

print("\nNEGATIVE PAYMENT DELAYS:")
print((paid["delay_days"] < 0).sum())

# STEP 6: Inspect customer payment behaviour
print("\nSAMPLE PAYMENT RECORDS:")
print(
    paid[
        ["cust_number", "due_in_date",
         "clear_date", "delay_days", "late_payment"]
    ].head(10)
)

# STEP 7: Inspect duplicate records
print("\nEXACT DUPLICATE ROWS:")
print(df.duplicated().sum())
