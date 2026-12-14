

import pandas as pd

# STEP 1: Load processed paid invoices
df = pd.read_csv(
    "data/processed/paid_invoices.csv",
    dtype={"cust_number": "string"}
)

df["posting_date"] = pd.to_datetime(
    df["posting_date"],
    errors="coerce"
)

# STEP 2: Load original dataset
raw = pd.read_csv(
    "data/dataset_project.csv",
    dtype={"cust_number": "string"}
)

raw = raw.drop_duplicates().copy()

# Convert dates
raw["posting_date"] = pd.to_datetime(
    raw["posting_date"],
    errors="coerce"
)

raw["clear_date"] = pd.to_datetime(
    raw["clear_date"],
    errors="coerce"
)

raw["due_in_date"] = pd.to_datetime(
    pd.to_numeric(
        raw["due_in_date"],
        errors="coerce"
    ).astype("Int64").astype("string"),
    format="%Y%m%d",
    errors="coerce"
)

# STEP 3: Keep valid historical paid invoices
history = raw[
    (raw["isOpen"] == 0) &
    raw["cust_number"].notna() &
    raw["posting_date"].notna() &
    raw["clear_date"].notna() &
    raw["due_in_date"].notna() &
    (raw["clear_date"] >= raw["posting_date"])
].copy()

# STEP 4: Calculate payment delay
history["delay_days"] = (
    history["clear_date"] - history["due_in_date"]
).dt.days

history["late_payment"] = (
    history["delay_days"] > 0
).astype(int)

# STEP 5: Generate customer history
features = []

for _, invoice in df.iterrows():

    customer = invoice["cust_number"]
    invoice_date = invoice["posting_date"]

    # Only payments cleared strictly before invoice posting
    previous = history[
        (history["cust_number"] == customer) &
        (history["clear_date"] < invoice_date)
    ]

    count = len(previous)

    if count > 0:
        late_rate = previous["late_payment"].mean()
        avg_delay = previous["delay_days"].mean()
    else:
        late_rate = float("nan")
        avg_delay = float("nan")

    features.append({
        "previous_invoice_count": count,
        "previous_late_rate": late_rate,
        "previous_avg_delay": avg_delay
    })

# STEP 6: Add features
customer_features = pd.DataFrame(features)

df = pd.concat(
    [df.reset_index(drop=True), customer_features],
    axis=1
)

# STEP 7: Save
df.to_csv(
    "data/processed/paid_invoices_with_history.csv",
    index=False
)

print("CUSTOMER FEATURES CREATED!")

print("\nDATASET SHAPE:", df.shape)

print("\nMISSING CUSTOMER HISTORY:")
print(
    df[
        ["previous_late_rate", "previous_avg_delay"]
    ].isna().sum()
)

print("\nSAMPLE RECORDS:")
print(df.head())

print("\nCUSTOMER HISTORY SUMMARY:")
print(
    df[
        [
            "previous_invoice_count",
            "previous_late_rate",
            "previous_avg_delay"
        ]
    ].describe()
)
