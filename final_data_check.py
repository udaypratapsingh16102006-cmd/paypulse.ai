
import pandas as pd

df = pd.read_csv(
    "data/dataset_project.csv",
    dtype={"cust_number": "string"}
)

# Remove exact duplicate rows for analysis
df = df.drop_duplicates().copy()

# 1. Check repeated document IDs
print("\nDUPLICATE DOCUMENT IDs:")
print(df["doc_id"].duplicated().sum())

# 2. Check repeated invoice IDs
print("\nDUPLICATE INVOICE IDs:")
print(df["invoice_id"].duplicated().sum())

# 3. Check customer ID formatting
print("\nCUSTOMER ID LENGTHS:")
print(df["cust_number"].str.len().value_counts().sort_index())

# 4. Compare amounts by invoice status
print("\nAMOUNT BY INVOICE STATUS:")
print(
    df.groupby("isOpen")["total_open_amount"]
    .agg(["count", "mean", "median", "min", "max"])
)

# 5. Compare amounts by currency and status
print("\nAMOUNT BY CURRENCY AND STATUS:")
print(
    df.groupby(["invoice_currency", "isOpen"])
    ["total_open_amount"]
    .agg(["count", "mean", "median"])
)

# 6. Check missing invoice IDs
print("\nMISSING INVOICE IDs:")
print(df["invoice_id"].isnull().sum())
