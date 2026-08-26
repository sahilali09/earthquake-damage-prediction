import os
import joblib
import xgboost as xgb
import numpy as np
import pandas as pd

MODEL_PATH = "models/xgboost.json"
PREPROCESSOR_PATH = "models/preprocessor.pkl"

print("=" * 60)
print("EARTHQUAKE DAMAGE MODEL — ARTIFACT VERIFICATION")
print("=" * 60)

print("\n[1] Checking artifact files...")

assert os.path.exists(MODEL_PATH), f"Missing: {MODEL_PATH}"
assert os.path.exists(PREPROCESSOR_PATH), f"Missing: {PREPROCESSOR_PATH}"

print("✓ xgboost.json found")
print("✓ preprocessor.pkl found")

print("\n[2] Loading artifacts...")

model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

print(f"✓ Model loaded: {type(model).__name__}")
print(f"✓ Preprocessor loaded: {type(preprocessor).__name__}")

# 3. Verify model input dimensions
print("\n[3] Checking model input dimensions...")

print(f"XGBoost expects: {model.n_features_in_} features")

assert model.n_features_in_ == 74, (
    f"Expected XGBoost to require 74 features, "
    f"got {model.n_features_in_}"
)

print("✓ XGBoost expects exactly 74 features")


# 4. Verify preprocessor output
print("\n[4] Checking preprocessor output...")

feature_names = preprocessor.get_feature_names_out()

print(f"Preprocessor output features: {len(feature_names)}")

assert len(feature_names) == 74, (
    f"Expected preprocessor to produce 74 features, "
    f"got {len(feature_names)}"
)

print("✓ Preprocessor produces exactly 74 features")


# 5. Verify OneHotEncoder configuration
print("\n[5] Checking OneHotEncoder...")

encoder = preprocessor.named_transformers_["categorical"]

print(f"Encoder: {type(encoder).__name__}")
print(f"handle_unknown: {encoder.handle_unknown}")

assert encoder.handle_unknown == "ignore"

print("✓ OneHotEncoder uses handle_unknown='ignore'")


# 6. Verify model classes
print("\n[6] Checking model classes...")

print(f"Model classes: {model.classes_}")

assert len(model.classes_) == 3

print("✓ Model contains 3 classes")


# 7. Final artifact verification
print("\n" + "=" * 60)
print("ARTIFACT STRUCTURE VERIFICATION PASSED")
print("=" * 60)

# 8. Test complete inference pipeline
print("\n[8] Testing complete inference pipeline...")

sample = pd.DataFrame([{
    # Original numeric features
    "count_floors_pre_eq": 2,
    "age": 15,
    "area_percentage": 6,
    "height_percentage": 5,
    "count_families": 1,

    # Categorical features
    "land_surface_condition": "t",
    "foundation_type": "r",
    "roof_type": "n",
    "ground_floor_type": "f",
    "other_floor_type": "q",
    "position": "s",
    "plan_configuration": "d",
    "legal_ownership_status": "v",

    # Geographic features
    "geo_level_1_id": 10,
    "geo_level_2_id": 100,
    "geo_level_3_id": 1000,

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

    # Engineered features
    "age_is_missing": 0,
    "weak_material_count": 1,
    "strong_material_count": 1,
    "material_quality_score": 0,
    "total_secondary_uses": 0,
    "vulnerability_index": 150
}])

print(f"Raw input shape: {sample.shape}")

assert sample.shape[1] == 44

X_encoded = preprocessor.transform(sample)

print(f"Encoded input shape: {X_encoded.shape}")

assert X_encoded.shape == (1, 74)

# Prediction
prediction = model.predict(X_encoded)
probabilities = model.predict_proba(X_encoded)[0]

print(f"Raw prediction: {prediction[0]}")
print(f"Probabilities: {probabilities}")

assert prediction[0] in [0, 1, 2]
assert len(probabilities) == 3
assert np.isclose(probabilities.sum(), 1.0)

# Convert zero-based model class to damage grade
damage_grade = int(prediction[0]) + 1

print(f"Predicted Damage Grade: {damage_grade}")

print("\nClass probabilities:")
print(f"Grade 1: {probabilities[0]:.4f}")
print(f"Grade 2: {probabilities[1]:.4f}")
print(f"Grade 3: {probabilities[2]:.4f}")

print("\n" + "=" * 60)
print("COMPLETE INFERENCE TEST PASSED")
print("=" * 60)