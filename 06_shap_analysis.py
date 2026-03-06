import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

print("🔍 Starting SHAP Explainable AI Analysis...")

# 1. Load Data
df_train = pd.read_csv('Train_Spatial.csv')
features = joblib.load('features_list.pkl')
X = df_train[features]

# Take a random sample for SHAP to speed up processing (e.g., 2000 points)
# TreeExplainer is fast, but computing SHAP values for 30k rows can take a minute.
X_sample = X.sample(n=2000, random_state=42)

# 2. Load the Best Model (XGBoost)
print("   ... Loading optimized XGBoost model")
xgb_model = joblib.load('model_xgb_spatial.pkl')

# 3. Initialize SHAP Explainer
print("   ... Calculating SHAP values")

# 🔥 FINAL FIX FOR XGBOOST 2.X vs SHAP
# Instead of passing the model structure (which is causing SHAP parsing bugs),
# we treat it as a generic model and pass the 'predict' function explicitly.
# This forces SHAP to use the Exact/Permutation explainer and completely bypasses the XGBoost internals bug.
explainer = shap.Explainer(xgb_model.predict, X_sample)
shap_values = explainer(X_sample)

# 4. Generate SHAP Summary Plot
print("   ... Generating Summary Plot")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values.values, X_sample, show=False)
plt.title("SHAP Summary Plot - XGBoost (Global Importance)")
plt.tight_layout()
plt.savefig('Figure_SHAP_Summary.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Generate Dependence Plot (for top feature, e.g., temp, rain_7day, or NDVI)
# We will identify the most important feature from SHAP values dynamically:
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
top_feature_idx = np.argmax(mean_abs_shap)
top_feature_name = features[top_feature_idx]

print(f"   ... Generating Dependence Plot for {top_feature_name}")
plt.figure(figsize=(8, 5))
shap.dependence_plot(top_feature_name, shap_values.values, X_sample, show=False)
plt.title(f"SHAP Dependence Plot: {top_feature_name}")
plt.tight_layout()
plt.savefig(f'Figure_SHAP_Dependence_{top_feature_name}.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ SUCCESS: SHAP Analysis Complete! Plots saved.")
