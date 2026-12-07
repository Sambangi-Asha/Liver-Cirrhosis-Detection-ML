from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "HealthCareData.xlsx"

df = pd.read_excel(DATA_PATH)
df.columns = df.columns.str.strip()

TARGET = (
    "Predicted Value(Out Come-Patient suffering "
    "from liver  cirrosis or not)"
)

print("=" * 65)
print("ADVANCED DATASET INSPECTION")
print("=" * 65)

# Normalize target labels
labels = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

df = df.loc[labels.notna()].copy()
df[TARGET] = labels.loc[labels.notna()].astype(int)

df = df.drop(columns=["S.NO"], errors="ignore")

X = df.drop(columns=[TARGET])

# 1. Missing value percentages
print("\n1. MISSING VALUE PERCENTAGES")

missing = X.isna().mean().mul(100)
missing = missing[missing > 0].sort_values(
    ascending=False
)

print(missing.round(2).to_string())

# 2. Features with high missing values
print("\n2. FEATURES WITH MORE THAN 50% MISSING")

print(missing[missing > 50].to_string())

# 3. Inspect categorical features
print("\n3. CATEGORICAL FEATURE INSPECTION")

categorical = X.select_dtypes(
    exclude="number"
).columns

for col in categorical:
    print("\n" + "-" * 60)
    print("Column:", col)
    print("Unique values:", X[col].nunique())
    print("Data type:", X[col].dtype)

    print(
        X[col]
        .value_counts(dropna=False)
        .head(15)
        .to_string()
    )

# 4. Check numerical conversion problems
print("\n4. NUMERICAL CONVERSION INSPECTION")

suspect_columns = [
    "TG",
    "LDL",
    "Total Bilirubin    (mg/dl)",
    "A/G Ratio"
]

for col in suspect_columns:
    if col not in X.columns:
        continue

    original = X[col]
    converted = pd.to_numeric(
        original, errors="coerce"
    )

    invalid = original.notna() & converted.isna()

    print("\nColumn:", col)
    print("Non-numeric entries:", invalid.sum())

    print(
        original[invalid]
        .value_counts()
        .head(20)
        .to_string()
    )

# 5. Numerical feature summary
print("\n5. NUMERICAL FEATURE SUMMARY")

print(
    X.select_dtypes(include="number")
    .describe()
    .T.round(2)
    .to_string()
)

# 6. Duplicate feature records
print("\n6. DUPLICATE FEATURE RECORDS")

print(
    "Duplicate feature rows:",
    X.duplicated().sum()
)

# 7. Ultrasound and target relationship
print("\n7. ULTRASOUND VS TARGET")

usg = "USG Abdomen (diffuse liver or  not)"

if usg in df.columns:
    print(
        pd.crosstab(
            df[usg],
            df[TARGET],
            margins=True
        ).to_string()
    )

# 8. Missing values by class
print("\n8. MISSING VALUES BY CLASS")

for label in [0, 1]:
    subset = df.loc[df[TARGET] == label]

    print("\nClass:", label)
    print("Records:", len(subset))

    missing_by_class = (
        subset.isna().mean() * 100
    )

    print(
        missing_by_class[missing_by_class > 0]
        .sort_values(ascending=False)
        .round(2)
        .to_string()
    )

print("\n" + "=" * 65)
print("ADVANCED INSPECTION COMPLETED")
print("Original dataset: PRESERVED")
print("No permanent modifications performed")
print("=" * 65)