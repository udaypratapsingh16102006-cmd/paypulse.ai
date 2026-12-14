
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

import joblib

# STEP 1: Load processed paid invoices
df = pd.read_csv(
    "data/processed/paid_invoices_with_history.csv"
)

# STEP 2: Convert posting date
df["posting_date"] = pd.to_datetime(
    df["posting_date"]
)

# STEP 3: Sort invoices chronologically
df = df.sort_values("posting_date").reset_index(drop=True)

# STEP 4: Select features
numeric_features = [
    "days_to_due",
    "posting_month",
    "posting_weekday",
    "previous_invoice_count",
    "previous_late_rate",
    "previous_avg_delay"
]

categorical_features = [
    "invoice_currency",
    "cust_payment_terms"
]

X = df[numeric_features + categorical_features]
y = df["late_payment"]

# STEP 5: Chronological 80:20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("TRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

print(
    "\nTRAINING DATE RANGE:",
    df["posting_date"].iloc[0],
    "to",
    df["posting_date"].iloc[split_index - 1]
)

print(
    "\nTESTING DATE RANGE:",
    df["posting_date"].iloc[split_index],
    "to",
    df["posting_date"].iloc[-1]
)

# STEP 6: Prepare numerical and categorical data

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# STEP 7: Create ML model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# STEP 8: Train the model
print("\nTRAINING MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY!")

# STEP 9: Make predictions
predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

# STEP 10: Evaluate the model
print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print(
    "\nROC-AUC SCORE:",
    round(roc_auc_score(y_test, probabilities), 4)
)

print(
    "\nPR-AUC SCORE:",
    round(average_precision_score(y_test, probabilities), 4)
)

# STEP 11: Save trained model

joblib.dump(
    model,
    "data/processed/paypulse_model_v2.pkl"
)

print("\nIMPROVED MODEL SAVED SUCCESSFULLY!")