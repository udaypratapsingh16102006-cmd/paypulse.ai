
import pandas as pd

# Load our invoice dataset
df = pd.read_csv("data/dataset_project.csv")

# 1. Display first five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# 2. Check number of rows and columns
print("\nDATASET SHAPE:")
print(df.shape)

# 3. Display all column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# 4. Check data types
print("\nDATA TYPES:")
print(df.dtypes)

# 5. Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 6. Basic statistical information
print("\nSTATISTICAL SUMMARY:")
print(df.describe(include="all"))
