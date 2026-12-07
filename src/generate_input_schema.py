from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "cleaned_data.csv"
MODEL_DIR = ROOT / "model"

df = pd.read_csv(DATA_PATH)

with open(
    MODEL_DIR / "model_metadata.json",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

schema = {
    "numerical_features": {},
    "categorical_features": {}
}

for feature in metadata["numerical_features"]:
    values = pd.to_numeric(
        df[feature], errors="coerce"
    ).dropna()

    schema["numerical_features"][feature] = {
        "min": float(values.min()),
        "max": float(values.max()),
        "default": float(values.median())
    }

for feature in metadata["categorical_features"]:
    values = df[feature].dropna().astype(str)

    schema["categorical_features"][feature] = {
        "options": sorted(values.unique().tolist()),
        "default": str(values.mode().iloc[0])
    }

output_path = MODEL_DIR / "input_schema.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(schema, file, indent=4, allow_nan=False)

print("=" * 60)
print("INPUT SCHEMA GENERATED SUCCESSFULLY")
print("=" * 60)

print(
    "Numerical features:",
    len(schema["numerical_features"])
)

print(
    "Categorical features:",
    len(schema["categorical_features"])
)

print("Output:", output_path)
print("Individual patient records exported: No")
print("Original dataset: PRESERVED")
print("Trained model: PRESERVED")