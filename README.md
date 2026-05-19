# 🏚️ Earthquake Building Damage Prediction (Gorkha Earthquake)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-XGBoost_%7C_LightGBM-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## 📌 Project Overview
Following the devastating Gorkha Earthquake in Nepal, this project uses machine learning to predict the degree of structural damage to buildings. Using a dataset of over 260,000 buildings, the goal is to identify high-risk structural vulnerabilities and assist urban planners in resource allocation and retrofitting strategies.

## 💡 Key Policy Recommendations (Data-Driven Insights)
![SHAP Feature Impact](plots/shap_summary.png)
*Figure 1: SHAP Summary Plot revealing the local impact of features like geographic location, vulnerability index, and material quality on predicting Grade 3 (Total Destruction) damage.*
By combining Exploratory Data Analysis (EDA) with model feature importance (via SHAP) and geographic ablation studies, this project yields the following actionable insights:

1. **Prioritize Retrofitting by Material Score:** Mud-mortar buildings show significantly higher collapse rates. The model's engineered `material_quality_score` proves that replacing these with RC-engineered structures is the #1 protective factor.
2. **Restrict Height in Vulnerable Zones:** A custom `vulnerability_index` (age × height × floors) revealed that cumulative structural risk is exponential. Non-engineered buildings in high-risk zones should be capped at 2 floors.
3. **Mandatory Inspections for Older/Unrecorded Buildings:** Buildings over 30 years old, or those lacking official age records (imputed missing values), consistently rank as high-risk across all tree-based models.
4. **Geographic Risk Zoning:** An ablation study revealed a ~16% drop in model performance when location data was removed, proving the model accurately captures local soil amplification and fault line proximity. These predictions can generate high-resolution pre-disaster risk maps.

## ⚙️ Technical Approach & Challenges Solved
* **Handling Class Imbalance:** Grade 2 damage dominates (~57%). Implemented class weighting (`min_child_weight` in XGBoost and computed inverse-frequency weights in Deep Neural Networks) to ensure fair treatment of minority classes.
* **Metric Optimization:** Optimized for **Micro-F1** (DrivenData competition standard) to handle the ordinal, imbalanced multiclass target.
* **Feature Engineering:** Condensed sparse binary flags into aggregate counts (`total_secondary_uses`), handled high-cardinality geographic IDs natively using histogram-based tree splits, and imputed sentinel outlier values cleanly.
* **Model Explainability:** Deployed **SHAP (SHapley Additive exPlanations)** to break open the "black box" of the XGBoost model, providing local, per-building explanations for predicted damage grades.

## 📊 Model Performance
| Model | Micro-F1 Score | Notes |
| :--- | :--- | :--- |
| **XGBoost (Champion)** | ~0.72 | Handles missing values naturally; best balance of speed and F1. |
| **LightGBM** | ~0.68 | Fastest training time; native high-cardinality handling. |
| **Random Forest** | ~0.60 | Robust baseline ensemble. |
| **Deep Neural Network** | ~0.57 | Custom Keras implementation with class weighting. |

## 🛠️ How to Run
1. Clone the repository.
2. Ensure data files (`train_values.csv`, `train_labels.csv`) are placed in the `/data` folder.
3. Run the main Jupyter Notebook: `earthquake_damage_model.ipynb`
