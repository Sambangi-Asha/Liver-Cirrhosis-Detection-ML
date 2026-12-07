from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    permutation_test_score
)
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "cleaned_data.csv"
MODEL_PATH = ROOT / "model" / "validated_pipeline.joblib"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

SEED = 42

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["target"])
y = df["target"].astype(int)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

print("=" * 65)
print("MODEL RELIABILITY AUDIT")
print("=" * 65)

# Create a fresh preprocessing and model pipeline
def build_pipeline(features):

    numeric = features.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = features.select_dtypes(
        exclude="number"
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median"
                )),
                ("scaler", StandardScaler())
            ]),
            numeric
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ]),
            categorical
        )
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED
        ))
    ])

# -------------------------------------------------
# TEST 1: Single-feature evaluation
# -------------------------------------------------

print("\n1. SINGLE-FEATURE EVALUATION")

single_results = []

for col in X.columns:

    X_single = X[[col]]

    pipeline = build_pipeline(X_single)

    predictions = cross_val_predict(
        pipeline,
        X_single,
        y,
        cv=cv
    )

    score = balanced_accuracy_score(
        y, predictions
    )

    single_results.append({
        "Feature": col,
        "Balanced Accuracy": score
    })

single_results = pd.DataFrame(single_results)

single_results = single_results.sort_values(
    "Balanced Accuracy",
    ascending=False
)

print(
    single_results.round(4).to_string(index=False)
)

single_results.to_csv(
    RESULT_DIR / "single_feature_audit.csv",
    index=False
)

# -------------------------------------------------
# TEST 2: Logistic Regression coefficients
# -------------------------------------------------

print("\n2. MODEL FEATURE COEFFICIENTS")

model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = (
    preprocessor.get_feature_names_out()
)

coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Absolute Coefficient": np.abs(coefficients)
})

importance = importance.sort_values(
    "Absolute Coefficient",
    ascending=False
)

print(
    importance.head(20)
    .round(4)
    .to_string(index=False)
)

importance.to_csv(
    RESULT_DIR / "feature_coefficients.csv",
    index=False
)

# -------------------------------------------------
# TEST 3: Label permutation
# -------------------------------------------------

print("\n3. LABEL PERMUTATION TEST")

pipeline = build_pipeline(X)

score, permutation_scores, pvalue = (
    permutation_test_score(
        pipeline,
        X,
        y,
        scoring="balanced_accuracy",
        cv=cv,
        n_permutations=30,
        random_state=SEED,
        n_jobs=1
    )
)

print("Original CV score:", round(score, 4))

print(
    "Mean shuffled-label score:",
    round(permutation_scores.mean(), 4)
)

print(
    "Maximum shuffled-label score:",
    round(permutation_scores.max(), 4)
)

print("Permutation p-value:", round(pvalue, 4))

# -------------------------------------------------
# TEST 4: Feature ablation
# -------------------------------------------------

print("\n4. FEATURE ABLATION TEST")

ranked_features = single_results[
    "Feature"
].tolist()

ablation_results = []

for count in [0, 1, 3, 5, 10]:

    removed = ranked_features[:count]

    X_reduced = X.drop(columns=removed)

    pipeline = build_pipeline(X_reduced)

    predictions = cross_val_predict(
        pipeline,
        X_reduced,
        y,
        cv=cv
    )

    score = balanced_accuracy_score(
        y, predictions
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    ablation_results.append({
        "Removed Features": count,
        "Remaining Features": X_reduced.shape[1],
        "Balanced Accuracy": score,
        "Specificity": tn / (tn + fp),
        "Sensitivity": tp / (tp + fn)
    })

    print("\nRemoved top features:", count)
    print("Removed:", removed)
    print("Remaining:", X_reduced.shape[1])
    print("Balanced accuracy:", round(score, 4))
    print("Confusion matrix:")
    print([[int(tn), int(fp)], [int(fn), int(tp)]])

ablation_results = pd.DataFrame(ablation_results)

ablation_results.to_csv(
    RESULT_DIR / "feature_ablation.csv",
    index=False
)

print("\nABLATION SUMMARY")

print(
    ablation_results.round(4)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("MODEL AUDIT COMPLETED")
print("Original dataset: PRESERVED")
print("Trained model: PRESERVED")
print("Audit reports saved:", RESULT_DIR)
print("=" * 65)