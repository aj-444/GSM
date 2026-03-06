import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
import matplotlib.pyplot as plt

print("🏛️ Starting Advanced Stacking & Validation...")

# 1. Load Original Test Data (Spatial Holdout Set)
df_test = pd.read_csv('Test_Spatial.csv')
features = joblib.load('features_list.pkl')
target = 'smap'

X_test_full = df_test[features].values
y_test_full = df_test[target].values
groups_test = df_test['point_id'].values

# 2. Split Spatial Test Data into Calibration (for Stacker) and Final Testing
gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
calib_idx, final_idx = next(gss.split(X_test_full, y_test_full, groups=groups_test))

X_calib, y_calib = X_test_full[calib_idx], y_test_full[calib_idx]
X_final, y_final = X_test_full[final_idx], y_test_full[final_idx]

print(f"   Calibration Samples: {len(X_calib)}")
print(f"   Final Test Samples:  {len(X_final)}")

# 3. Load Base Models
print("   ... Loading Base Models")
rf  = joblib.load('model_rf_spatial.pkl')
xgb = joblib.load('model_xgb_spatial.pkl')
scaler = joblib.load('scaler_spatial.pkl')

class SoilMoistureNN(nn.Module):
    def __init__(self, input_dim):
        super(SoilMoistureNN, self).__init__()
        self.layer1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.layer2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.layer3 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        # Note: dropout is only active during training, so we don't strictly need it in inference definition if we call eval(), but we'll include it for architecture consistency
        self.dropout = nn.Dropout(0.2)
    def forward(self, x):
        x = self.relu(self.bn1(self.layer1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.layer2(x)))
        x = self.dropout(x)
        x = self.relu(self.layer3(x))
        return self.output(x)

mlp = SoilMoistureNN(len(features))
mlp.load_state_dict(torch.load('model_mlp_spatial.pth', weights_only=True))
mlp.eval()

def get_predictions(X_data):
    p_rf = rf.predict(X_data)
    p_xgb = xgb.predict(X_data)
    
    # MLP requires scaled data as tensors
    X_tensor = torch.tensor(scaler.transform(X_data), dtype=torch.float32)
    with torch.no_grad():
        p_mlp = mlp(X_tensor).numpy().flatten()
        
    return np.column_stack((p_rf, p_xgb, p_mlp))

# 4. Train Meta-Model
print("   ... Generating predictions for Calibration Set")
stack_calib = get_predictions(X_calib)

# Constrain meta-weights to be positive for physically meaningful blending
meta_model = LinearRegression(positive=True)
meta_model.fit(stack_calib, y_calib)

print("\n🤖 OPTIMAL WEIGHTS FOUND:")
print(f"   RandomForest: {meta_model.coef_[0]:.4f}")
print(f"   XGBoost:      {meta_model.coef_[1]:.4f}")
print(f"   PyTorch MLP:  {meta_model.coef_[2]:.4f}")
print(f"   (Intercept):  {meta_model.intercept_:.4f}")

# 5. Final Sub-Validation
print("\n   ... Testing on Spatial Final Hold-Out Set")
stack_final = get_predictions(X_final)
final_pred  = meta_model.predict(stack_final)

r2   = r2_score(y_final, final_pred)
rmse = np.sqrt(mean_squared_error(y_final, final_pred))
mae  = mean_absolute_error(y_final, final_pred)

print("\n🏆 SPATIAL HOLDOUT RESULTS (Thesis Ready):")
print(f"   R² Score: {r2:.4f}")
print(f"   RMSE:     {rmse:.4f}")
print(f"   MAE:      {mae:.4f}")

# 6. Save Stacker
joblib.dump(meta_model, 'model_stacker_spatial.pkl')

# 7. Model Comparison Density Plot
print("\n📊 Generating Model Comparison Plot...")
best_single_model_preds = xgb.predict(X_final) # since XGB is usually top

import seaborn as sns
plt.figure(figsize=(10, 6))
sns.kdeplot(y_final, label="Ground Truth ($SMAP$)", color="black", linewidth=2.5)
sns.kdeplot(best_single_model_preds, label="XGBoost (Best Single)", linestyle="--", color="blue")
sns.kdeplot(final_pred, label="Stacked Ensemble (Meta-Model)", linestyle="-.", color="red")
plt.title("Soil Moisture Distribution: Ground Truth vs. Predictions")
plt.xlabel("Volumetric Soil Moisture (m³/m³)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig('Figure_Spatial_Density_Comparison.png', dpi=300)
plt.close()

print("✅ SUCCESS: Advanced Ensembling Complete!")
