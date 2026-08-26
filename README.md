# Earthquake Building Damage Prediction

A machine-learning application that predicts earthquake building damage grades using the final XGBoost model from the audited project notebook.

> **Demo:** [(https://earthquake-damage-prediction.streamlit.app/)]  

## Project Overview

This project uses building structural, material, geographic, and usage characteristics to predict earthquake damage severity.

The dataset contains **260,601 building records** and **38 original predictors**. The final pipeline engineers additional structural features, applies the fitted categorical preprocessing pipeline, and uses XGBoost for multiclass prediction.

**Damage grades:**

- **Grade 1:** Low damage
- **Grade 2:** Medium damage
- **Grade 3:** Almost complete destruction

## Final Model

The final selected model is **XGBoost**.

| Metric | Score |
|---|---:|
| Accuracy | **0.7426** |
| Micro-F1 | **0.7426** |
| Macro-F1 | **0.6896** |

The model was evaluated on the held-out test set.

## Inference Pipeline

```text
User building characteristics
            ↓
Feature engineering
            ↓
44 engineered features
            ↓
Saved OneHotEncoder / ColumnTransformer
            ↓
74 encoded features
            ↓
Saved XGBoost model
            ↓
Predicted damage grade
            ↓
Class probabilities
```

The deployed application uses the same feature-engineering logic and fitted preprocessing pipeline used during model training.

## Feature Engineering

The final pipeline includes:

- `age_is_missing`
- `weak_material_count`
- `strong_material_count`
- `material_quality_score`
- `total_secondary_uses`
- `vulnerability_index`

The age sentinel `995` is treated as missing and imputed using the training median of **15.0**.

## Repository Structure

```text
earthquake-building-damage-prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── xgboost.json
│   └── preprocessor.pkl
│
├── notebook/
│   └── earthquake_damage_model.ipynb
│
└── tests/
    ├── verify_artifacts.py
    └── test_inference.py
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/sahilali09/earthquake-damage-prediction.git
cd earthquake-building-damage-prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open locally in your browser.

## Verification

The deployment artifacts have been verified for:

- successful model loading;
- successful preprocessing loading;
- 44 engineered input features;
- 74 encoded model features;
- three output classes;
- valid class probabilities;
- standard inference;
- age-unavailable inference using the training median.

Run:

```bash
python tests/verify_artifacts.py
python tests/test_inference.py
```

## Explainability

The training notebook includes SHAP-based analysis of the XGBoost model.

SHAP is used for **model analysis in the notebook** and is not required for the core Streamlit inference application.

## Limitations

This application is a machine-learning demonstration and should not be interpreted as an engineering inspection, structural-safety assessment, or causal analysis.

Predicted probabilities are model outputs and are **not calibrated estimates of actual structural failure risk**.

Geographic variables contribute predictive information, so model-derived structural interpretations should be treated cautiously.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
