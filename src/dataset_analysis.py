from pathlib import Path
import pandas as pd

# Dataset path
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "HealthCareData.xlsx"

# Load dataset
df = pd.read_excel(DATA_PATH)
df.columns = df.columns.str.strip()

TARGET = "Predicted Value(Out Come-Patient suffering from liver  cirrosis or not)"

print("=" * 60)
print("LIVER CIRRHOSIS DATASET ANALYSIS")
print("=" * 60)

print("\nDataset shape:", df.shape)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# Column names
print("\nCOLUMN NAMES:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

# Missing values
print("\nMISSING VALUES:")
missing = df.isnull().sum()
print(missing[missing > 0])

# Duplicate records
print("\nDuplicate rows:", df.duplicated().sum())

# Target distribution
print("\nORIGINAL TARGET DISTRIBUTION:")
print(df[TARGET].value_counts(dropna=False))

# Normalize target labels
labels = (
    df[TARGET]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({"yes": 1, "no": 0})
)

# Remove records with unknown target labels
valid_mask = labels.notna()

clean_df = df.loc[valid_mask].copy()
clean_df[TARGET] = labels.loc[valid_mask].astype(int)

# Remove serial number
clean_df = clean_df.drop(columns=["S.NO"], errors="ignore")

# Separate features and target
X = clean_df.drop(columns=[TARGET])
y = clean_df[TARGET]

print("\nCLEANED DATASET SUMMARY:")
print("Removed records:", (~valid_mask).sum())
print("Valid records:", len(clean_df))
print("Input features:", X.shape[1])

print("\nCLEANED CLASS DISTRIBUTION:")
print("Cirrhosis positive:", (y == 1).sum())
print("Cirrhosis negative:", (y == 0).sum())

print("\nCLASS PERCENTAGES:")
print(y.value_counts(normalize=True) * 100)

# Majority-class baseline
baseline = y.value_counts(normalize=True).max() * 100
print(f"\nMajority class baseline: {baseline:.2f}%")

print("\nNUMERICAL FEATURES:")
print(X.select_dtypes(include="number").columns.tolist())

print("\nCATEGORICAL FEATURES:")
print(X.select_dtypes(exclude="number").columns.tolist())

print("\n" + "=" * 60)
print("DATASET ANALYSIS COMPLETED")
print("Original dataset: PRESERVED")
print("No imputation or resampling performed")
print("=" * 60)