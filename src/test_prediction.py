from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "cleaned_data.csv")

model = joblib.load(
    ROOT / "model" / "validated_pipeline.joblib"
)

X = df.drop(columns=["target"])

print("\nVALID INPUT RANGES")
print("=" * 60)

features = [
    "Duration of alcohol consumption(years)",
    "Direct    (mg/dl)",
    "SGOT/AST      (U/L)"
]

for col in features:
    print(f"\n{col}")
    print("Minimum:", X[col].min())
    print("Maximum:", X[col].max())

# Test negative records
negative = X.loc[df["target"] == 0].copy()

predictions = model.predict(negative)

print("\nNEGATIVE PREDICTION TEST")
print("=" * 60)

print("Total negative samples:", len(negative))
print("Predicted negative:", (predictions == 0).sum())
print("Predicted positive:", (predictions == 1).sum())

# Generate synthetic inputs using negative-class
# aggregate statistics
example = {}

for col in X.columns:
    if pd.api.types.is_numeric_dtype(X[col]):
        value = negative[col].median()

        if pd.isna(value):
            value = X[col].median()

        example[col] = float(value)
    else:
        modes = negative[col].dropna().mode()

        if modes.empty:
            modes = X[col].dropna().mode()

        example[col] = modes.iloc[0]

example_df = pd.DataFrame(
    [example],
    columns=X.columns
)

prediction = model.predict(example_df)[0]

print("\nSYNTHETIC TEST INPUTS")
print("=" * 60)

for col, value in example.items():
    print(f"{col}: {value}")

print("\nPredicted class:", prediction)

if prediction == 0:
    print("Result: Cirrhosis Negative")
else:
    print("Result: Cirrhosis Positive")

print("\nTEST COMPLETED")
print("Model and dataset: PRESERVED")
