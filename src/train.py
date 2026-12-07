from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "cleaned_data.csv"

MODEL_DIR = ROOT / "model"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

SEED = 42

print("=" * 65)
print("LIVER CIRRHOSIS MODEL TRAINING")
print("=" * 65)

# --------------------------------------------------
# 2. Load cleaned dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["target"])
y = df["target"].astype(int)

print("\nDataset shape:", df.shape)
print("Features:", X.shape[1])

print("\nClass distribution:")
print(y.value_counts().sort_index())

if y.value_counts().min() < 5:
    raise ValueError("Insufficient minority-class records.")

# --------------------------------------------------
# 3. Identify feature types
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nNumerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# --------------------------------------------------
# 4. Leakage-safe preprocessing
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 5. Define machine learning models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        random_state=SEED
    ),

    "Ridge Classifier": RidgeClassifier(
        class_weight="balanced"
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    ),

    "SVM": SVC(
        kernel="rbf",
        class_weight="balanced",
        random_state=SEED
    ),

    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=2
    )
}

# --------------------------------------------------
# 6. Helper functions
# --------------------------------------------------

def create_pipeline(name):
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", clone(models[name]))
    ])

def fit_model(name, pipeline, X_train, y_train):

    if name == "XGBoost":
        weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        pipeline.fit(
            X_train,
            y_train,
            classifier__sample_weight=weights
        )

    else:
        pipeline.fit(X_train, y_train)

    return pipeline

def evaluate(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Sensitivity": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "Specificity": (
            tn / (tn + fp) if tn + fp else 0
        ),

        "Macro F1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

def select_model(X_train, y_train):

    inner_cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED
    )

    scores = {}

    for name in models:

        fold_scores = []

        for train_idx, val_idx in inner_cv.split(
            X_train, y_train
        ):

            X_inner_train = X_train.iloc[train_idx]
            y_inner_train = y_train.iloc[train_idx]

            X_inner_val = X_train.iloc[val_idx]
            y_inner_val = y_train.iloc[val_idx]

            pipeline = create_pipeline(name)

            fit_model(
                name,
                pipeline,
                X_inner_train,
                y_inner_train
            )

            predictions = pipeline.predict(X_inner_val)

            score = balanced_accuracy_score(
                y_inner_val,
                predictions
            )

            fold_scores.append(score)

        scores[name] = float(np.mean(fold_scores))

    best_name = max(scores, key=scores.get)

    return best_name, scores

# --------------------------------------------------
# 7. Nested cross-validation
# --------------------------------------------------

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

outer_predictions = np.zeros(len(y), dtype=int)

model_predictions = {
    name: np.zeros(len(y), dtype=int)
    for name in models
}

baseline_predictions = np.zeros(len(y), dtype=int)

fold_results = []

print("\nSTARTING NESTED CROSS-VALIDATION")

for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y),
    start=1
):

    print("\n" + "-" * 65)
    print(f"OUTER FOLD {fold}/5")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("Training records:", len(X_train))
    print("Validation records:", len(X_test))
    print("Validation negatives:", int((y_test == 0).sum()))

    # Select model using only outer training data
    best_name, inner_scores = select_model(
        X_train, y_train
    )

    print("\nInner CV balanced accuracy:")

    for name, score in inner_scores.items():
        print(f"{name}: {score:.4f}")

    print("Selected model:", best_name)

    # Evaluate all six fixed candidates
    for name in models:

        pipeline = create_pipeline(name)

        fit_model(
            name,
            pipeline,
            X_train,
            y_train
        )

        predictions = pipeline.predict(X_test)

        model_predictions[name][test_idx] = predictions

        if name == best_name:
            outer_predictions[test_idx] = predictions

    # Majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")

    dummy.fit(X_train, y_train)

    baseline_predictions[test_idx] = dummy.predict(X_test)

    metrics = evaluate(
        y_test,
        outer_predictions[test_idx]
    )

    fold_results.append({
        "Fold": fold,
        "Selected Model": best_name,
        **metrics
    })

    print(
        "Outer balanced accuracy:",
        round(metrics["Balanced Accuracy"], 4)
    )

# --------------------------------------------------
# 8. Compare model performance
# --------------------------------------------------

comparison = []

for name, predictions in model_predictions.items():

    comparison.append({
        "Model": name,
        **evaluate(y, predictions)
    })

comparison.append({
    "Model": "Majority Baseline",
    **evaluate(y, baseline_predictions)
})

results = pd.DataFrame(comparison)

results = results.sort_values(
    "Balanced Accuracy",
    ascending=False
)

results.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

pd.DataFrame(fold_results).to_csv(
    RESULT_DIR / "nested_cv_folds.csv",
    index=False
)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(results.round(4).to_string(index=False))

# --------------------------------------------------
# 9. Evaluate nested model selection
# --------------------------------------------------

nested_metrics = evaluate(y, outer_predictions)

print("\nNESTED CV PERFORMANCE:")

for metric, value in nested_metrics.items():
    print(f"{metric}: {value:.4f}")

# --------------------------------------------------
# 10. Save model comparison chart
# --------------------------------------------------

plt.figure(figsize=(12, 6))

sns.barplot(
    data=results,
    x="Balanced Accuracy",
    y="Model"
)

plt.xlim(0, 1)
plt.title("Machine Learning Model Comparison")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "model_comparison.png",
    dpi=200
)

plt.close()

# --------------------------------------------------
# 11. Save nested CV confusion matrix
# --------------------------------------------------

cm = confusion_matrix(
    y,
    outer_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Cirrhosis", "Cirrhosis"],
    yticklabels=["No Cirrhosis", "Cirrhosis"]
)

plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.title("Nested Cross-Validation Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()

# --------------------------------------------------
# 12. Select final model using full dataset CV
# --------------------------------------------------

print("\nSELECTING FINAL MODEL")

final_name, final_scores = select_model(X, y)

for name, score in final_scores.items():
    print(f"{name}: {score:.4f}")

print("\nFinal selected model:", final_name)

# Refit selected pipeline on all available records
final_pipeline = create_pipeline(final_name)

fit_model(
    final_name,
    final_pipeline,
    X,
    y
)

# --------------------------------------------------
# 13. Save new model without overwriting old model
# --------------------------------------------------

model_path = MODEL_DIR / "validated_pipeline.joblib"

joblib.dump(final_pipeline, model_path)

metadata = {
    "model_name": final_name,
    "total_records": len(df),
    "feature_count": X.shape[1],
    "feature_names": X.columns.tolist(),
    "numerical_features": numeric_features,
    "categorical_features": categorical_features,
    "class_distribution": {
        str(k): int(v)
        for k, v in y.value_counts().items()
    },
    "selection_scores": final_scores,
    "nested_cv_metrics": nested_metrics,
    "sklearn_version": sklearn.__version__,
    "xgboost_version": xgboost.__version__,
    "validation": "Internal nested stratified CV",
    "clinical_use": False
}

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

# --------------------------------------------------
# 14. Final report
# --------------------------------------------------

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETED")
print("=" * 65)

print("Selected model:", final_name)
print("Model saved:", model_path)
print("Results saved:", RESULT_DIR)
print("Original model: PRESERVED")
print("Original dataset: PRESERVED")
print("SMOTE: NOT USED")
print("Clinical validation: NOT PERFORMED")
print("=" * 65)