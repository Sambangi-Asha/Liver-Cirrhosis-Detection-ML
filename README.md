# 🩺 Liver Cirrhosis Detection Using Machine Learning

An experimental machine learning system for liver cirrhosis classification using clinical and laboratory features, with a Streamlit-based prediction interface.

## 📌 Project Overview

Liver cirrhosis is a chronic liver condition that can lead to serious health complications. This project explores machine learning techniques for classifying liver cirrhosis using structured healthcare data.

Originally developed during the SmartBridge AI & ML internship, the project was subsequently enhanced with improved preprocessing, nested cross-validation, model reliability analysis and an interactive prediction interface.

## ✨ Key Features

- Comprehensive dataset analysis and cleaning
- Duplicate detection and removal
- Comparison of six machine learning algorithms
- Stratified nested cross-validation
- Class imbalance handling
- Feature ablation and reliability analysis
- Interactive Streamlit prediction interface
- Positive and negative classification demonstrations

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## 📊 Dataset Overview

The dataset was provided by SmartBridge during the AI & ML internship.

| Parameter | Value |
|---|---:|
| Original records | 950 |
| Original columns | 42 |
| Cleaned records | 862 |
| Selected input features | 27 |
| Positive samples | 851 |
| Negative samples | 11 |

The original dataset and trained model are not distributed in this repository because redistribution permissions have not been independently verified.

## 🧠 Machine Learning Algorithms

1. Logistic Regression
2. Ridge Classifier
3. K-Nearest Neighbors
4. Random Forest
5. Support Vector Machine
6. XGBoost

Logistic Regression was selected as the final model following the internal evaluation.

## ⚙️ Project Workflow

```mermaid
flowchart TD
    A[Healthcare Dataset] --> B[Data Inspection]
    B --> C[Data Cleaning]
    C --> D[Feature Selection]
    D --> E[Preprocessing Pipeline]
    E --> F[Nested Cross-Validation]
    F --> G[Model Comparison]
    G --> H[Model Reliability Audit]
    H --> I[Final Model]
    I --> J[Streamlit Application]
    J --> K[Classification Output]
```

## 📈 Model Evaluation

The six evaluated models achieved the following internal out-of-fold results.

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Balanced Accuracy | 100% |
| Precision | 100% |
| Sensitivity | 100% |
| Specificity | 100% |
| Macro F1 Score | 100% |

### Model Comparison

![Model Comparison](results/model_comparison.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## 🔍 Model Reliability Analysis

Additional experiments were conducted to investigate the unusually high internal evaluation scores:

- Single-feature analysis
- Feature ablation testing
- Label permutation testing
- Majority-class baseline comparison
- Duplicate auditing

The majority-class baseline achieved approximately 98.72% accuracy but only 50% balanced accuracy, demonstrating why accuracy alone is insufficient for imbalanced datasets.

## ⚠️ Model Limitations

- The dataset is severely imbalanced.
- Only 11 negative samples remain after cleaning.
- The dataset was inspected before cross-validation.
- Potential dataset-specific shortcuts and leakage cannot be completely ruled out.
- No independent external clinical validation has been performed.
- Perfect internal evaluation scores do not establish real-world diagnostic accuracy.

## 🖥️ Application Screenshots

### Prediction Interface

![Application Interface](screenshots/application_interface.png)

### Positive Prediction — Class 1

![Positive Prediction](screenshots/positive_prediction.png)

### Negative Prediction — Class 0

![Negative Prediction](screenshots/negative_prediction.png)

These screenshots demonstrate experimental model inference using synthetic test inputs, not clinical diagnoses.

## 📁 Project Structure

```text
Liver-Cirrhosis-Detection-ML/
├── .streamlit/
├── data/
├── model/
├── results/
├── screenshots/
├── src/
├── .gitignore
├── README.md
├── requirements.txt
└── streamlit_app.py
```

## 🚀 Installation and Execution

Clone the repository and install the required dependencies.

```bash
pip install -r requirements.txt
```

To reproduce the training workflow, obtain an authorized copy of the original dataset and place it in the data directory as HealthCareData.xlsx.

Run the following commands from the project root:

```bash
python src/data_cleaning.py
python src/train.py
python src/generate_input_schema.py
```

Launch the application:

```bash
streamlit run streamlit_app.py
```

**Note:** The dataset, trained model and generated input schema are intentionally excluded. Live predictions require these artifacts to be generated locally.

## 🎯 Future Enhancements

- Collect a larger and more balanced dataset.
- Perform independent external validation.
- Investigate potential feature leakage.
- Improve model generalization.
- Explore explainable AI techniques.

## 👩‍💻 Author

**Sambangi Asha Jyothi**

B.Tech — Artificial Intelligence & Data Science

GitHub: [Sambangi-Asha](https://github.com/Sambangi-Asha)

## 🙏 Acknowledgements

SmartBridge AI & ML Internship Program for providing the initial project opportunity and dataset.

## ⚕️ Disclaimer

This project is intended exclusively for educational and research purposes. It is not a clinically validated medical diagnostic system and must not be used for medical decision-making.
