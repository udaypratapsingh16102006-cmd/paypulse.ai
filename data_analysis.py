
import pandas as pd

df = pd.read_csv("data/dataset_project.csv")

# 1. Check open and closed invoices
print("\nINVOICE STATUS:")
print(df["isOpen"].value_counts())

# 2. Check actual date values
date_columns = [
    "clear_date",
    "posting_date",
    "document_create_date",
    "due_in_date",
    "baseline_create_date"
]

print("\nDATE SAMPLES:")
for col in date_columns:
    print(f"\n{col}:")
    print(df[col].head(5).tolist())

# 3. Check invoice currencies
print("\nCURRENCIES:")
print(df["invoice_currency"].value_counts())

# 4. Check payment terms
print("\nPAYMENT TERMS:")
print(df["cust_payment_terms"].value_counts().head(10))

# 5. Check duplicate records
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

# 6. Check invoice amount distribution
print("\nINVOICE AMOUNT SUMMARY:")
print(df["total_open_amount"].describe())

# 7. Check customer records
print("\nUNIQUE CUSTOMERS:")
print(df["cust_number"].nunique())
