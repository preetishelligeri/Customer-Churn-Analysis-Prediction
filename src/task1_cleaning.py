"""Task 1: Data Cleaning and Preprocessing
- Handle missing values
- One-hot encode categorical variables
"""
import pandas as pd
from common import RAW, CLEAN, ENCODED, OUT

df = pd.read_csv(RAW)
log = []
log.append(f"Raw shape: {df.shape}")
log.append(f"Duplicate customerIDs: {df.customerID.duplicated().sum()}")
log.append(f"Explicit NaN cells: {int(df.isna().sum().sum())}")

# TotalCharges is stored as text; blank strings are hidden missing values
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
missing = df[df.TotalCharges.isna()]
log.append(f"Hidden missing TotalCharges after conversion: {len(missing)} rows "
           f"(all have tenure = {sorted(missing.tenure.unique())})")

# These customers are brand new (tenure 0, nothing billed yet) -> TotalCharges = 0 is the logical value
df.loc[df.TotalCharges.isna(), "TotalCharges"] = 0.0
log.append("Imputed TotalCharges = 0 for tenure-0 customers (not yet billed).")

# Tidy categories
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
for c in ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]:
    df[c] = df[c].replace({"No phone service": "No", "No internet service": "No"})
log.append("Collapsed 'No phone service' / 'No internet service' into 'No' for add-on columns "
           "(information is already carried by PhoneService / InternetService).")
df["Churn_flag"] = (df.Churn == "Yes").astype(int)
log.append(f"Remaining missing values: {int(df.isna().sum().sum())}")
df.to_csv(CLEAN, index=False)

# One-hot encoding (drop_first avoids the dummy-variable trap)
cat_cols = df.select_dtypes("object").columns.drop(["customerID", "Churn"]).tolist()
enc = pd.get_dummies(df.drop(columns=["customerID", "Churn"]), columns=cat_cols, drop_first=True, dtype=int)
enc.to_csv(ENCODED, index=False)
log.append(f"One-hot encoded {len(cat_cols)} categorical columns: {cat_cols}")
log.append(f"Encoded shape: {enc.shape}")
(OUT / "task1_log.txt").write_text("\n".join(log))
print("\n".join(log))
