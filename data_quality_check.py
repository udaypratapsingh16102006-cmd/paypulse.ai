
import pandas as pd

df = pd.read_csv(
    "data/dataset_project.csv",
    dtype={"cust_number": "string"}
)

# Remove exact duplicate rows only for this inspection
df = df.drop_duplicates().copy()

# 1. Find customers with the most invoices
customer_counts = df["cust_number"].value_counts()

print("\nTOP 10 CUSTOMERS BY INVOICE COUNT:")
print(customer_counts.head(10))

# 2. Investigate CCU013
customer = df[df["cust_number"] == "CCU013"]

print("\nCCU013 DETAILS:")
print("Total records:", len(customer))
print("Open invoices:", (customer["isOpen"] == 1).sum())
print("Closed invoices:", (customer["isOpen"] == 0).sum())
print("Total invoice amount:", customer["total_open_amount"].sum())

# 3. Check duplicate document IDs
print("\nDUPLICATE DOCUMENT IDs:")
print(df["doc_id"].duplicated().sum())

# 4. Check duplicate invoice IDs
print("\nDUPLICATE INVOICE IDs:")
print(df["invoice_id"].duplicated().sum())

# 5. Check customer ID lengths
print("\nCUSTOMER ID LENGTH DISTRIBUTION:")
print(df["cust_number"].str.len().value_counts().sort_index())

# 6. Check date range
print("\nPOSTING DATE RANGE:")
print(df["posting_date"].min())
print(df["posting_date"].max())

# 7. Check invoice amount by currency
print("\nAMOUNT BY CURRENCY:")
print(
    df.groupby("invoice_currency")["total_open_amount"]
    .agg(["count", "mean", "min", "max"])
)

print("\nDATA QUALITY CHECK COMPLETED!")
