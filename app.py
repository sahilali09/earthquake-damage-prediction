import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "xgboost.json"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.pkl"

# Add the real repository URL before publishing.
GITHUB_URL = ""

MODEL_METRICS = {
    "Accuracy": 0.7426,
    "Micro-F1": 0.7426,
    "Macro-F1": 0.6896,
}

GRADE_DESCRIPTIONS = {
    1: "Low damage",
    2: "Medium damage",
    3: "Almost complete destruction",
}

CATEGORICAL_COLS = [
    "land_surface_condition",
    "foundation_type",
    "roof_type",
    "ground_floor_type",
    "other_floor_type",
    "position",
    "plan_configuration",
    "legal_ownership_status",
]

WEAK_MATERIALS = [
    "has_superstructure_adobe_mud",
    "has_superstructure_mud_mortar_stone",
    "has_superstructure_mud_mortar_brick",
    "has_superstructure_bamboo",
]

STRONG_MATERIALS = [
    "has_superstructure_cement_mortar_brick",
    "has_superstructure_cement_mortar_stone",
    "has_superstructure_rc_engineered",
]

SECONDARY_USE_COLS = [
    "has_secondary_use",
    "has_secondary_use_agriculture",
    "has_secondary_use_hotel",
    "has_secondary_use_rental",
    "has_secondary_use_institution",
    "has_secondary_use_school",
    "has_secondary_use_industry",
    "has_secondary_use_health_post",
    "has_secondary_use_gov_office",
    "has_secondary_use_use_police",
    "has_secondary_use_other",
]


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(f"Missing preprocessor: {PREPROCESSOR_PATH}")

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    if model.n_features_in_ != 74:
        raise ValueError(
            f"Model expects {model.n_features_in_} features; expected 74."
        )

    if len(preprocessor.get_feature_names_out()) != 74:
        raise ValueError(
            "Preprocessor does not produce the expected 74 features."
        )

    return model, preprocessor


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the audited notebook's inference feature engineering."""
    df = raw_df.copy()

    # Preserve information carried by the age sentinel.
    df["age_is_missing"] = (df["age"] == 995).astype(int)

    # Exact superstructure engineering from the notebook.
    weak_cols = [c for c in WEAK_MATERIALS if c in df.columns]
    strong_cols = [c for c in STRONG_MATERIALS if c in df.columns]

    df["weak_material_count"] = df[weak_cols].sum(axis=1)
    df["strong_material_count"] = df[strong_cols].sum(axis=1)
    df["material_quality_score"] = (
        df["strong_material_count"] - df["weak_material_count"]
    )

    # Exact secondary-use aggregation from the notebook.
    secondary_cols = [c for c in SECONDARY_USE_COLS if c in df.columns]
    df["total_secondary_uses"] = df[secondary_cols].sum(axis=1)

    # Exact notebook age handling.
    df["age"] = df["age"].replace(995, np.nan)
    df["age"] = df["age"].fillna(15.0)

    # Exact notebook vulnerability feature.
    df["vulnerability_index"] = (
        df["age"]
        * df["height_percentage"]
        * df["count_floors_pre_eq"]
    )

    return df


def build_raw_input(
    geo_level_1_id,
    geo_level_2_id,
    geo_level_3_id,
    count_floors_pre_eq,
    age,
    area_percentage,
    height_percentage,
    count_families,
    categorical_values,
    superstructure_values,
    secondary_values,
):
    return pd.DataFrame([{
        "geo_level_1_id": geo_level_1_id,
        "geo_level_2_id": geo_level_2_id,
        "geo_level_3_id": geo_level_3_id,
        "count_floors_pre_eq": count_floors_pre_eq,
        "age": age,
        "area_percentage": area_percentage,
        "height_percentage": height_percentage,
        "count_families": count_families,
        **categorical_values,
        **superstructure_values,
        **secondary_values,
    }])


st.set_page_config(
    page_title="Earthquake Building Damage Prediction",
    page_icon="🏗️",
    layout="wide",
)

st.title("Earthquake Building Damage Prediction")
st.caption(
    "XGBoost inference using the audited training feature-engineering "
    "and preprocessing pipeline."
)

st.info(
    "This is a machine-learning demonstration. It is not an engineering "
    "inspection or structural-safety assessment."
)

try:
    model, preprocessor = load_artifacts()
except Exception as exc:
    st.error(f"Unable to load deployment artifacts: {exc}")
    st.stop()


with st.sidebar:
    st.header("Project")
    st.write(
        "Final model: XGBoost\n\n"
        "Engineered features: 44\n\n"
        "Encoded model features: 74"
    )

    st.subheader("Test performance")
    for metric, value in MODEL_METRICS.items():
        st.metric(metric, f"{value:.4f}")

    if GITHUB_URL:
        st.link_button("GitHub Repository", GITHUB_URL)
    else:
        st.caption("https://github.com/sahilali09/earthquake-damage-prediction.git")

    st.caption(
        "Damage Grade 1 = low, 2 = medium, 3 = almost complete destruction."
    )


st.header("Building characteristics")

with st.form("prediction_form"):
    st.subheader("Location")
    c1, c2, c3 = st.columns(3)

    with c1:
        geo_level_1_id = st.number_input(
            "Geo Level 1 ID", 0, 30, 10, 1
        )
    with c2:
        geo_level_2_id = st.number_input(
            "Geo Level 2 ID", 0, 1427, 100, 1
        )
    with c3:
        geo_level_3_id = st.number_input(
            "Geo Level 3 ID", 0, 12567, 1000, 1
        )

    st.subheader("Building structure")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        count_floors_pre_eq = st.number_input(
            "Floors before earthquake", 1, 10, 2, 1
        )
    with c2:
        age_unknown = st.checkbox("Age unavailable")
        age = st.number_input(
            "Building age (years)",
            0,
            200,
            15,
            1,
            disabled=age_unknown,
        )
    with c3:
        area_percentage = st.number_input(
            "Area percentage", 0, 100, 6, 1
        )
    with c4:
        height_percentage = st.number_input(
            "Height percentage", 0, 100, 5, 1
        )

    count_families = st.number_input(
        "Number of families", 0, 50, 1, 1
    )

    st.subheader("Building categories")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        land_surface_condition = st.selectbox(
            "Land surface condition", ["t", "o", "n"]
        )
        foundation_type = st.selectbox(
            "Foundation type", ["r", "w", "i", "u", "h"]
        )
    with c2:
        roof_type = st.selectbox(
            "Roof type", ["n", "q", "x"]
        )
        ground_floor_type = st.selectbox(
            "Ground floor type", ["f", "x", "v", "z", "m"]
        )
    with c3:
        other_floor_type = st.selectbox(
            "Other floor type", ["q", "x", "j", "s"]
        )
        position = st.selectbox(
            "Position", ["t", "s", "j", "o"]
        )
    with c4:
        plan_configuration = st.selectbox(
            "Plan configuration",
            ["d", "u", "s", "q", "m", "c", "a", "n", "f", "o"],
        )
        legal_ownership_status = st.selectbox(
            "Legal ownership status", ["v", "a", "r", "w"]
        )

    categorical_values = {
        "land_surface_condition": land_surface_condition,
        "foundation_type": foundation_type,
        "roof_type": roof_type,
        "ground_floor_type": ground_floor_type,
        "other_floor_type": other_floor_type,
        "position": position,
        "plan_configuration": plan_configuration,
        "legal_ownership_status": legal_ownership_status,
    }

    st.subheader("Superstructure")

    superstructure_labels = {
        "has_superstructure_adobe_mud": "Adobe / mud",
        "has_superstructure_mud_mortar_stone": "Mud mortar - stone",
        "has_superstructure_stone_flag": "Stone",
        "has_superstructure_cement_mortar_stone": "Cement mortar - stone",
        "has_superstructure_mud_mortar_brick": "Mud mortar - brick",
        "has_superstructure_cement_mortar_brick": "Cement mortar - brick",
        "has_superstructure_timber": "Timber",
        "has_superstructure_bamboo": "Bamboo",
        "has_superstructure_rc_non_engineered": "RC non-engineered",
        "has_superstructure_rc_engineered": "RC engineered",
        "has_superstructure_other": "Other",
    }

    superstructure_values = {}
    cols = st.columns(3)

    for i, (key, label) in enumerate(superstructure_labels.items()):
        with cols[i % 3]:
            superstructure_values[key] = st.checkbox(
                label,
                key=f"superstructure_{key}"
            )

    st.subheader("Secondary use")

    secondary_values = {}
    cols = st.columns(3)

    for i, key in enumerate(SECONDARY_USE_COLS):
        label = (
            "Any secondary use"
            if key == "has_secondary_use"
            else key.replace("has_secondary_use_", "")
            .replace("_", " ")
            .title()
        )

        with cols[i % 3]:
            secondary_values[key] = st.checkbox(
                label,
                key=f"secondary_{key}"
            )

    submitted = st.form_submit_button(
        "Predict Damage Grade",
        type="primary",
        use_container_width=True,
    )


if submitted:
    try:
        raw_age = 995 if age_unknown else age

        raw_df = build_raw_input(
            geo_level_1_id,
            geo_level_2_id,
            geo_level_3_id,
            count_floors_pre_eq,
            raw_age,
            area_percentage,
            height_percentage,
            count_families,
            categorical_values,
            superstructure_values,
            secondary_values,
        )

        if raw_df.isnull().any().any():
            raise ValueError("Missing or invalid input values detected.")

        engineered_df = engineer_features(raw_df)

        expected_features = list(preprocessor.feature_names_in_)

        if set(engineered_df.columns) != set(expected_features):
            missing = sorted(set(expected_features) - set(engineered_df.columns))
            extra = sorted(set(engineered_df.columns) - set(expected_features))
            raise ValueError(
                f"Feature contract mismatch. Missing={missing}; Extra={extra}"
            )

        # Preserve the exact feature ordering captured by the fitted preprocessor.
        engineered_df = engineered_df[expected_features]

        if engineered_df.shape[1] != 44:
            raise ValueError(
                f"Expected 44 engineered features, got {engineered_df.shape[1]}."
            )

        encoded = preprocessor.transform(engineered_df)

        if encoded.shape[1] != 74:
            raise ValueError(
                f"Expected 74 encoded features, got {encoded.shape[1]}."
            )

        probabilities = model.predict_proba(encoded)[0]
        predicted_class = int(np.argmax(probabilities))
        damage_grade = predicted_class + 1
        confidence = float(probabilities[predicted_class])

        st.divider()
        st.header("Prediction")

        left, right = st.columns([1, 2])

        with left:
            st.metric("Predicted Damage Grade", f"Grade {damage_grade}")
            st.write(GRADE_DESCRIPTIONS[damage_grade])

        with right:
            st.subheader("Class probabilities")

            probability_df = pd.DataFrame(
                {
                    "Damage Grade": [
                        "Grade 1 — Low",
                        "Grade 2 — Medium",
                        "Grade 3 — Almost complete destruction",
                    ],
                    "Probability": probabilities,
                }
            )

            st.bar_chart(
                probability_df.set_index("Damage Grade")
            )

            for grade, probability in enumerate(probabilities, start=1):
                st.write(f"**Grade {grade}:** {probability:.1%}")

        st.subheader("Interpretation")

        if confidence >= 0.70:
            confidence_text = (
                "The model assigns relatively high probability to this grade."
            )
        elif confidence >= 0.50:
            confidence_text = (
                "The model favors this grade, but meaningful probability "
                "remains on other grades."
            )
        else:
            confidence_text = (
                "The prediction is uncertain because probability is "
                "substantially distributed across grades."
            )

        st.write(
            f"The model predicts **Damage Grade {damage_grade}** "
            f"({GRADE_DESCRIPTIONS[damage_grade].lower()}) with an estimated "
            f"probability of **{confidence:.1%}**. {confidence_text}"
        )

        st.caption(
            "Probabilities are model outputs and are not calibrated estimates "
            "of actual structural failure risk."
        )

    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
