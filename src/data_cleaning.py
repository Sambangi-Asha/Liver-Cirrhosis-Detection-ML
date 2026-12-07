from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "HealthCareData.xlsx"
OUTPUT_PATH = ROOT / "data" / "cleaned_data.csv"

TARGET = (
    "Predicted Value(Out Come-Patient suffering "
    "from liver  cirrosis or not)"
)

print("=" * 65)
print("LIVER CIRRHOSIS DATA CLEANING")
print("=" * 65)

# 1. Load original dataset
df = pd.read_excel(DATA_PATH)
df.columns = df.columns.str.strip()

print("\nOriginal dataset shape:", df.shape)

# 2. Normalize target labels
labels = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

valid_mask = labels.notna()

print("Unknown labels removed:", (~valid_mask).sum())

df = df.loc[valid_mask].copy()
df[TARGET] = labels.loc[valid_mask].astype(int)

# 3. Exclude unreliable or potentially biased features
drop_columns = [
    "S.NO",
    "Place(location where the patient lives)",
    "USG Abdomen (diffuse liver or  not)",
    "MCH  (picograms/cell)",
    "MCHC  (grams/deciliter)",
    "RBC  (million cells/microliter)",
    "TCH",
    "TG",
    "LDL",
    "HDL",
    "A/G Ratio",
    "Quantity of alcohol consumption (quarters/day)",
    "Platelet Count  (lakhs/mm)",
    "Albumin   (g/dl)",
    "Globulin  (g/dl)"
]

removed = [c for c in drop_columns if c in df.columns]

df = df.drop(columns=removed)

print("\nREMOVED COLUMNS:")

for col in removed:
    print("-", col)

# 4. Normalize categorical values
categorical_columns = df.select_dtypes(
    exclude="number"
).columns

for col in categorical_columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .str.lower()
    )

# 5. Correct known invalid categories
family_col = "Family history of cirrhosis/ hereditary"

df[family_col] = df[family_col].where(
    df[family_col].isin(["yes", "no"])
)

# 6. Correct total bilirubin formatting
bilirubin_col = "Total Bilirubin    (mg/dl)"

df[bilirubin_col] = pd.to_numeric(
    df[bilirubin_col].replace({"o.4": "0.4"}),
    errors="coerce"
)

# 7. Split blood pressure into numerical features
bp_col = "Blood pressure (mmhg)"

bp = df[bp_col].str.extract(
    r"^\s*(\d+)\s*/\s*(\d+)\s*$"
)

df["Systolic_BP"] = pd.to_numeric(
    bp[0], errors="coerce"
)

df["Diastolic_BP"] = pd.to_numeric(
    bp[1], errors="coerce"
)

df = df.drop(columns=[bp_col])

# 8. Rename target
df = df.rename(columns={TARGET: "target"})

# 9. Remove exact duplicate records
before = len(df)

df = df.drop_duplicates().reset_index(drop=True)

print("\nDuplicate records removed:", before - len(df))

# 10. Check identical features with conflicting labels
feature_columns = [
    col for col in df.columns if col != "target"
]

conflicting_mask = df.duplicated(
    subset=feature_columns,
    keep=False
)

conflicts = df.loc[conflicting_mask]

print(
    "Rows with identical features and conflicting labels:",
    len(conflicts)
)

# Do not guess the correct diagnosis
if not conflicts.empty:
    df = df.loc[~conflicting_mask].copy()

# 11. Final feature separation
X = df.drop(columns=["target"])
y = df["target"]

# 12. Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

# 13. Display final summary
print("\n" + "=" * 65)
print("CLEANED DATASET SUMMARY")
print("=" * 65)

print("Final dataset shape:", df.shape)
print("Total valid records:", len(df))
print("Total input features:", X.shape[1])

print("\nCLASS DISTRIBUTION:")
print(y.value_counts().sort_index())

print("\nNUMERICAL FEATURES:")
for col in X.select_dtypes(include="number").columns:
    print("-", col)

print("\nCATEGORICAL FEATURES:")
for col in X.select_dtypes(exclude="number").columns:
    print("-", col)

print("\nREMAINING MISSING VALUES:")
missing = X.isna().sum()
print(missing[missing > 0].to_string())

print("\nDUPLICATE FEATURE ROWS:", X.duplicated().sum())

print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED")
print("Saved dataset:", OUTPUT_PATH)
print("Original Excel dataset: PRESERVED")
print("Imputation: NOT PERFORMED")
print("Scaling: NOT PERFORMED")
print("Resampling: NOT PERFORMED")
print("=" * 65)