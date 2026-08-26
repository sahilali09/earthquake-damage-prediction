from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost.json"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.pkl"


# Exact notebook feature-engineering logic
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


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduce the audited notebook's feature-engineering logic exactly.
    """
    df = raw_df.copy()

    # Preserve the age sentinel information.
    df["age_is_missing"] = (df["age"] == 995).astype(int)

    # Superstructure quality features.
    weak_cols = [c for c in WEAK_MATERIALS if c in df.columns]
    strong_cols = [c for c in STRONG_MATERIALS if c in df.columns]

    df["weak_material_count"] = df[weak_cols].sum(axis=1)
    df["strong_material_count"] = df[strong_cols].sum(axis=1)

    df["material_quality_score"] = (
        df["strong_material_count"]
        - df["weak_material_count"]
    )

    # Exact notebook-style dynamic secondary-use selection.
    secondary_use_cols = [
        c
        for c in df.columns
        if c.startswith("has_") and "secondary_use" in c
    ]

    df["total_secondary_uses"] = df[secondary_use_cols].sum(axis=1)

    # Exact age handling.
    df["age"] = df["age"].replace(995, np.nan)

    # Training median from the audited notebook.
    df["age"] = df["age"].fillna(15.0)

    # Exact notebook vulnerability feature.
    df["vulnerability_index"] = (
        df["age"]
        * df["height_percentage"]
        * df["count_floors_pre_eq"]
    )

    return df


# Build a raw building record
def make_raw_sample(age=15) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                # Geographic
                "geo_level_1_id": 10,
                "geo_level_2_id": 100,
                "geo_level_3_id": 1000,

                # Structural numeric
                "count_floors_pre_eq": 2,
                "age": age,
                "area_percentage": 6,
                "height_percentage": 5,
                "count_families": 1,

                # Categorical
                "land_surface_condition": "t",
                "foundation_type": "r",
                "roof_type": "n",
                "ground_floor_type": "f",
                "other_floor_type": "q",
                "position": "s",
                "plan_configuration": "d",
                "legal_ownership_status": "v",

                # Superstructure
                "has_superstructure_adobe_mud": 0,
                "has_superstructure_mud_mortar_stone": 1,
                "has_superstructure_stone_flag": 0,
                "has_superstructure_cement_mortar_stone": 0,
                "has_superstructure_mud_mortar_brick": 0,
                "has_superstructure_cement_mortar_brick": 1,
                "has_superstructure_timber": 0,
                "has_superstructure_bamboo": 0,
                "has_superstructure_rc_non_engineered": 0,
                "has_superstructure_rc_engineered": 0,
                "has_superstructure_other": 0,

                # Secondary use
                "has_secondary_use": 0,
                "has_secondary_use_agriculture": 0,
                "has_secondary_use_hotel": 0,
                "has_secondary_use_rental": 0,
                "has_secondary_use_institution": 0,
                "has_secondary_use_school": 0,
                "has_secondary_use_industry": 0,
                "has_secondary_use_health_post": 0,
                "has_secondary_use_gov_office": 0,
                "has_secondary_use_use_police": 0,
                "has_secondary_use_other": 0,
            }
        ]
    )


# Load deployment artifacts
def load_artifacts():
    assert MODEL_PATH.exists(), f"Missing model: {MODEL_PATH}"
    assert PREPROCESSOR_PATH.exists(), (
        f"Missing preprocessor: {PREPROCESSOR_PATH}"
    )

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return model, preprocessor


# Test 1: Standard input
def test_standard_inference():
    model, preprocessor = load_artifacts()

    raw = make_raw_sample(age=15)

    # 38 raw features
    assert raw.shape == (1, 38), (
        f"Expected 38 raw features, got {raw.shape}"
    )

    engineered = engineer_features(raw)

    # 44 engineered features
    assert engineered.shape == (1, 44), (
        f"Expected 44 engineered features, got {engineered.shape}"
    )

    assert engineered["age_is_missing"].iloc[0] == 0
    assert engineered["age"].iloc[0] == 15
    assert engineered["weak_material_count"].iloc[0] == 1
    assert engineered["strong_material_count"].iloc[0] == 1
    assert engineered["material_quality_score"].iloc[0] == 0
    assert engineered["total_secondary_uses"].iloc[0] == 0
    assert engineered["vulnerability_index"].iloc[0] == 150

    # Match the fitted preprocessor's training feature order.
    expected_features = list(preprocessor.feature_names_in_)
    engineered = engineered[expected_features]

    encoded = preprocessor.transform(engineered)

    assert encoded.shape == (1, 74), (
        f"Expected (1, 74), got {encoded.shape}"
    )

    assert model.n_features_in_ == 74

    probabilities = model.predict_proba(encoded)[0]
    prediction = int(model.predict(encoded)[0])
    damage_grade = prediction + 1

    assert prediction in (0, 1, 2)
    assert damage_grade in (1, 2, 3)

    assert probabilities.shape == (3,)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.isclose(probabilities.sum(), 1.0, atol=1e-6)

    print("\nSTANDARD INFERENCE PASSED")
    print(f"Raw features:       {raw.shape[1]}")
    print(f"Engineered features:{engineered.shape[1]}")
    print(f"Encoded features:   {encoded.shape[1]}")
    print(f"Prediction: Grade {damage_grade}")
    print(
        "Probabilities:",
        [round(float(p), 6) for p in probabilities],
    )


# Test 2: Age-unavailable path
def test_age_unavailable():
    model, preprocessor = load_artifacts()

    # 995 is the notebook's age sentinel.
    raw = make_raw_sample(age=995)

    engineered = engineer_features(raw)

    assert engineered["age_is_missing"].iloc[0] == 1
    assert engineered["age"].iloc[0] == 15.0

    expected_vulnerability = (
        15.0
        * engineered["height_percentage"].iloc[0]
        * engineered["count_floors_pre_eq"].iloc[0]
    )

    assert (
        engineered["vulnerability_index"].iloc[0]
        == expected_vulnerability
    )

    expected_features = list(preprocessor.feature_names_in_)
    engineered = engineered[expected_features]

    encoded = preprocessor.transform(engineered)
    probabilities = model.predict_proba(encoded)[0]

    assert encoded.shape == (1, 74)
    assert probabilities.shape == (3,)
    assert np.isclose(probabilities.sum(), 1.0, atol=1e-6)

    print("\nAGE-UNAVAILABLE INFERENCE PASSED")
    print("Sentinel 995 -> imputed age 15.0")
    print(
        "Probabilities:",
        [round(float(p), 6) for p in probabilities],
    )


# Main runner
if __name__ == "__main__":
    print("=" * 60)
    print("EARTHQUAKE DEPLOYMENT INFERENCE TEST")
    print("=" * 60)

    test_standard_inference()
    test_age_unavailable()

    print("\n" + "=" * 60)
    print("ALL INFERENCE TESTS PASSED")
    print("=" * 60)