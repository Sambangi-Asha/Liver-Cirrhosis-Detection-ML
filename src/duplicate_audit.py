from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "HealthCareData.xlsx"
CLEAN_PATH = ROOT / "data" / "cleaned_data.csv"

TARGET = (
    "Predicted Value(Out Come-Patient suffering "
    "from liver  cirrosis or not)"
)

df = pd.read_excel(DATA_PATH)
df.columns = df.columns.str.strip()

labels = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

df = df.loc[labels.notna()].copy()
df[TARGET] = labels.loc[labels.notna()].astype(int)

print("=" * 65)
print("DUPLICATE RECORD AUDIT")
print("=" * 65)

# Exclude serial number from duplicate comparison
original = df.drop(columns=["S.NO"], errors="ignore")

print("\n1. ORIGINAL LABELLED RECORDS")
print(original[TARGET].value_counts().sort_index())

# Identify exact duplicates before feature removal
duplicate_mask = original.duplicated(keep="first")

duplicates = original.loc[duplicate_mask]

print("\n2. ORIGINAL EXACT DUPLICATES")
print("Total duplicates:", len(duplicates))

print("\nDuplicates by class:")
print(
    duplicates[TARGET]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

# Check original unique records
unique_original = original.drop_duplicates()

print("\n3. ORIGINAL UNIQUE RECORDS")
print(
    unique_original[TARGET]
    .value_counts()
    .sort_index()
)

# Load cleaned dataset
cleaned = pd.read_csv(CLEAN_PATH)

print("\n4. CLEANED RECORDS")
print(cleaned["target"].value_counts().sort_index())

# Compare record counts
print("\n5. CLASS-WISE RECORD LOSS")

for label in [0, 1]:

    original_count = (
        original[TARGET] == label
    ).sum()

    unique_count = (
        unique_original[TARGET] == label
    ).sum()

    cleaned_count = (
        cleaned["target"] == label
    ).sum()

    print(f"\nClass {label}:")
    print("Original records:", original_count)
    print("Original unique records:", unique_count)
    print("Cleaned records:", cleaned_count)

    print(
        "Original duplicates:",
        original_count - unique_count
    )

    print(
        "Additional records removed during cleaning:",
        unique_count - cleaned_count
    )

# Check whether cleaned features are unique
X = cleaned.drop(columns=["target"])

print("\n6. FINAL DUPLICATE CHECK")
print("Duplicate feature rows:", X.duplicated().sum())

print("\n" + "=" * 65)
print("DUPLICATE AUDIT COMPLETED")
print("Original dataset: PRESERVED")
print("Cleaned dataset: PRESERVED")
print("No files modified")
print("=" * 65)