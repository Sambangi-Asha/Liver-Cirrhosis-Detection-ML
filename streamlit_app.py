from pathlib import Path
import json

import joblib
import pandas as pd
import sklearn
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Liver Cirrhosis Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
    color: #172b4d;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #126e78 !important;
    text-align: center;
}

h2, h3 {
    color: #126e78 !important;
}

[data-testid="stWidgetLabel"] p {
    color: #243b53 !important;
    font-weight: 500;
}

[data-testid="stForm"] {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #dce5ed;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #126e78;
    color: white;
    border: none;
    border-radius: 8px;
    min-height: 48px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #0b535b;
    color: white;
}

.subtitle {
    text-align: center;
    color: #526579;
    font-size: 18px;
    margin-bottom: 25px;
}

.result-positive {
    background-color: #fff1f2;
    border: 1px solid #fda4af;
    border-left: 6px solid #dc2626;
    padding: 22px;
    border-radius: 10px;
    color: #991b1b;
}

.result-negative {
    background-color: #ecfdf5;
    border: 1px solid #86efac;
    border-left: 6px solid #16a34a;
    padding: 22px;
    border-radius: 10px;
    color: #166534;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND CONFIGURATION
# =========================================================

@st.cache_data
def load_metadata():
    with open(
        MODEL_DIR / "model_metadata.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


@st.cache_data
def load_input_schema():
    with open(
        MODEL_DIR / "input_schema.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


@st.cache_resource
def load_model():
    return joblib.load(
        MODEL_DIR / "validated_pipeline.joblib"
    )


try:
    metadata = load_metadata()
    schema = load_input_schema()

    expected_version = metadata["sklearn_version"]

    if sklearn.__version__ != expected_version:
        st.error(
            "Scikit-learn version mismatch. "
            f"Required: {expected_version}. "
            f"Installed: {sklearn.__version__}."
        )
        st.stop()

    model = load_model()

except Exception as error:
    st.error(f"Unable to load application files: {error}")
    st.stop()


FEATURES = metadata["feature_names"]
NUMERICAL = metadata["numerical_features"]
CATEGORICAL = metadata["categorical_features"]

NUMERIC_SCHEMA = schema["numerical_features"]
CATEGORY_SCHEMA = schema["categorical_features"]


# =========================================================
# FEATURE VALIDATION
# =========================================================

if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != FEATURES:
        st.error("Model and metadata feature mismatch.")
        st.stop()

if (
    set(NUMERIC_SCHEMA) != set(NUMERICAL)
    or set(CATEGORY_SCHEMA) != set(CATEGORICAL)
    or set(FEATURES) != set(NUMERICAL + CATEGORICAL)
):
    st.error("Input schema and metadata feature mismatch.")
    st.stop()


# =========================================================
# APPLICATION HEADER
# =========================================================

st.title("🩺 Liver Cirrhosis Prediction System")

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Educational machine learning demonstration. "
    "Use synthetic test inputs only. "
    "This application is not a medical diagnostic tool."
)


# =========================================================
# INPUT GROUPS
# =========================================================

GROUPS = {
    "Demographic Information": [
        "Age",
        "Gender"
    ],

    "Lifestyle and Medical History": [
        "Duration of alcohol consumption(years)",
        "Type of alcohol consumed",
        "Hepatitis B infection",
        "Hepatitis C infection",
        "Diabetes Result",
        "Obesity",
        "Family history of cirrhosis/ hereditary"
    ],

    "Blood Pressure": [
        "Systolic_BP",
        "Diastolic_BP"
    ],

    "Blood Count Measurements": [
        "Hemoglobin  (g/dl)",
        "PCV  (%)",
        "MCV   (femtoliters/cell)",
        "Total Count",
        "Polymorphs  (%)",
        "Lymphocytes  (%)",
        "Monocytes   (%)",
        "Eosinophils   (%)",
        "Basophils  (%)"
    ],

    "Liver Function Measurements": [
        "Total Bilirubin    (mg/dl)",
        "Direct    (mg/dl)",
        "Indirect     (mg/dl)",
        "Total Protein     (g/dl)",
        "AL.Phosphatase      (U/L)",
        "SGOT/AST      (U/L)",
        "SGPT/ALT (U/L)"
    ]
}


# =========================================================
# DISPLAY LABELS
# =========================================================

DISPLAY_LABELS = {
    "Systolic_BP": "Systolic Blood Pressure (mmHg)",
    "Diastolic_BP": "Diastolic Blood Pressure (mmHg)",
    "Direct    (mg/dl)": "Direct Bilirubin (mg/dL)",
    "Indirect     (mg/dl)": "Indirect Bilirubin (mg/dL)",
    "Duration of alcohol consumption(years)":
        "Alcohol Consumption Duration (years)",
    "Family history of cirrhosis/ hereditary":
        "Family History of Cirrhosis"
}


# =========================================================
# INPUT WIDGET FUNCTION
# =========================================================

def render_input(feature):

    label = DISPLAY_LABELS.get(
        feature,
        " ".join(feature.split())
    )

    if feature in NUMERICAL:

        config = NUMERIC_SCHEMA[feature]

        return st.number_input(
            label=label,
            min_value=float(config["min"]),
            max_value=float(config["max"]),
            value=float(config["default"]),
            step=0.1,
            format="%.2f",
            key=feature,
            help=(
                f"Observed dataset range: "
                f"{config['min']} to {config['max']}"
            )
        )

    config = CATEGORY_SCHEMA[feature]

    options = config["options"]
    default = config["default"]

    index = (
        options.index(default)
        if default in options else 0
    )

    return st.selectbox(
        label=label,
        options=options,
        index=index,
        key=feature
    )


# =========================================================
# PREDICTION FORM
# =========================================================

inputs = {}

with st.form("prediction_form"):

    st.subheader("Enter Input Details")

    for group_name, group_features in GROUPS.items():

        st.markdown(f"### {group_name}")

        columns = st.columns(3)

        for index, feature in enumerate(group_features):

            if feature in FEATURES:

                with columns[index % 3]:
                    inputs[feature] = render_input(feature)

        st.divider()

    # Handle any additional metadata features
    remaining = [
        feature for feature in FEATURES
        if feature not in inputs
    ]

    if remaining:

        st.markdown("### Additional Measurements")

        columns = st.columns(3)

        for index, feature in enumerate(remaining):

            with columns[index % 3]:
                inputs[feature] = render_input(feature)

    submitted = st.form_submit_button(
        "Predict Liver Cirrhosis",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if submitted:

    try:

        invalid_features = []

        for feature in NUMERICAL:

            value = inputs[feature]
            config = NUMERIC_SCHEMA[feature]

            if not config["min"] <= value <= config["max"]:
                invalid_features.append(feature)

        if invalid_features:

            st.error(
                "Some inputs fall outside the observed "
                "dataset ranges."
            )

            st.write(invalid_features)

        else:

            # Warn about inconsistent bilirubin values.
            # Allow inference for software testing.

            total = inputs["Total Bilirubin    (mg/dl)"]
            direct = inputs["Direct    (mg/dl)"]
            indirect = inputs["Indirect     (mg/dl)"]

            if abs(total - (direct + indirect)) > 0.2:

                st.warning(
                    "The bilirubin measurements are "
                    "internally inconsistent. "
                    "This input should only be used "
                    "for software testing."
                )

            input_df = pd.DataFrame(
                [inputs],
                columns=FEATURES
            )

            with st.spinner("Processing input data..."):

                prediction = int(
                    model.predict(input_df)[0]
                )

            st.subheader("Prediction Result")

            if prediction == 1:

                st.markdown("""
                <div class="result-positive">
                    <h3>Cirrhosis-Labelled Pattern</h3>
                    <strong>Predicted Dataset Class: 1</strong>
                    <p>
                    The model classified the supplied inputs
                    into the cirrhosis-labelled category.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            elif prediction == 0:

                st.markdown("""
                <div class="result-negative">
                    <h3>Non-Cirrhosis-Labelled Pattern</h3>
                    <strong>Predicted Dataset Class: 0</strong>
                    <p>
                    The model classified the supplied inputs
                    into the non-cirrhosis-labelled category.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.error("Unexpected model prediction.")

            st.caption(
                "Experimental model output only. "
                "Neither prediction establishes the "
                "presence or absence of liver disease."
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    Liver Cirrhosis Prediction System<br>
    Machine Learning | Python | Scikit-learn | Streamlit<br>
    Developed by Sambangi Asha Jyothi<br><br>
    For educational and research demonstration only.
</div>
""", unsafe_allow_html=True)
