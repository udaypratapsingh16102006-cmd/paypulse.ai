
import pandas as pd

df = pd.read_csv("data/dataset_project.csv")

# Remove exact duplicate rows for this analysis
df = df.drop_duplicates().copy()

# Convert dates
df["clear_date"] = pd.to_datetime(df["clear_date"], errors="coerce")

df["due_in_date"] = pd.to_datetime(
    df["due_in_date"].astype("Int64").astype("string"),
    format="%Y%m%d",
    errors="coerce"
)

# Keep only closed invoices
paid = df[df["isOpen"] == 0].copy()

# Calculate payment delay
paid["delay_days"] = (
    paid["clear_date"] - paid["due_in_date"]
).dt.days

paid["late_payment"] = (
    paid["delay_days"] > 0
).astype(int)

# Overall results after duplicate removal
print("\nRECORDS AFTER REMOVING DUPLICATES:")
print(len(df))

print("\nPAID INVOICES:")
print(len(paid))

print("\nLATE AND ON-TIME COUNTS:")
print(paid["late_payment"].value_counts())

# Customer-level payment behaviour
customer_stats = paid.groupby("cust_number").agg(
    total_invoices=("late_payment", "count"),
    late_invoices=("late_payment", "sum"),
    average_delay=("delay_days", "mean")
)

customer_stats["late_payment_rate"] = (
    customer_stats["late_invoices"] /
    customer_stats["total_invoices"] * 100
)

# Sort customers by late payment rate
customer_stats = customer_stats.sort_values(
    "late_payment_rate", ascending=False
)

print("\nTOP 10 CUSTOMERS BY LATE PAYMENT RATE:")
print(customer_stats.head(10).round(2))

print("\nCUSTOMER STATISTICS:")
print(customer_stats.describe().round(2))

# Save results
customer_stats.to_csv("customer_summary.csv")

print("\nCustomer analysis saved successfully!")
