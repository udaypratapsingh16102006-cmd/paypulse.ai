
import pandas as pd

df = pd.read_csv(
    "data/processed/paid_invoices_with_history.csv",
    dtype={"cust_number": "string"}
)

# How many invoices does each customer have?
customer_counts = (
    df.groupby("cust_number")
    .size()
    .sort_values(ascending=False)
)

print("UNIQUE CUSTOMERS:", df["cust_number"].nunique())

print("\nTOP 10 CUSTOMERS BY INVOICE COUNT:")
print(customer_counts.head(10))

print("\nTOP 10 CUSTOMERS BY PREVIOUS HISTORY COUNT:")
print(
    df.groupby("cust_number")["previous_invoice_count"]
    .max()
    .sort_values(ascending=False)
    .head(10)
)

print("\nCUSTOMER HISTORY COUNT PERCENTILES:")
print(
    df["previous_invoice_count"].quantile(
        [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
    )
)

