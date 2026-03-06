import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("📊 Starting Point-to-Pixel Physical Ground Validation...")

# 1. Device and Model Definition for MLP
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SoilMoistureNN(nn.Module):
    def __init__(self, input_dim):
        super(SoilMoistureNN, self).__init__()
        self.layer1 = nn.Linear(input_dim, 128)
        self.bn1    = nn.BatchNorm1d(128)
        self.layer2 = nn.Linear(128, 64)
        self.bn2    = nn.BatchNorm1d(64)
        self.layer3 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = self.relu(self.bn1(self.layer1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.layer2(x)))
        x = self.dropout(x)
        x = self.relu(self.layer3(x))
        x = self.output(x)
        return x

csv_gee = "SCAN_GEE_Extracted_Features.csv"
csv_truth = "SCAN_GroundTruth_June2024.csv"

if not os.path.exists(csv_gee) or not os.path.exists(csv_truth):
    raise FileNotFoundError(f"Missing one of the required CSVs. Please ensure {csv_gee} and {csv_truth} are in the folder.")

df_gee = pd.read_csv(csv_gee)
df_truth = pd.read_csv(csv_truth)

# Convert Date strings to ensure perfect merging
df_gee['Date'] = pd.to_datetime(df_gee['Date']).dt.strftime('%Y-%m-%d')
df_truth['Date'] = pd.to_datetime(df_truth['Date']).dt.strftime('%Y-%m-%d')

# Drop lat/lon from the EE data so it doesn't create lat_x and lat_y duplicates during the merge
if 'lat' in df_gee.columns:
    df_gee = df_gee.drop(columns=['lat', 'lon'])

# Merge the Earth Engine covariates with the physical metal probe measurements
df = pd.merge(df_gee, df_truth, on=['station_id', 'Date'], how='inner')
df = df.dropna()

print(f"   ... Processing {len(df)} Exact Ground-Truth Synchronized Pixels")

features = joblib.load('features_list.pkl')
for f in features:
    if f not in df.columns:
        raise ValueError(f"Missing feature column: {f}")

X = df[features]
y_true = df['Ground_Truth_SM'].values

print("   ... Loading Physical Scale-Invariant Meta-Model")
scaler = joblib.load('scaler_spatial.pkl')
rf = joblib.load('model_rf_spatial.pkl')
xg = joblib.load('model_xgb_spatial.pkl')
stacker = joblib.load('model_stacker_spatial.pkl')

mlp = SoilMoistureNN(input_dim=len(features)).to(device)
mlp.load_state_dict(torch.load('model_mlp_spatial.pth', map_location=device))
mlp.eval()

# Scale & Predict 
X_scaled = scaler.transform(X)

pred_rf = rf.predict(X_scaled)
pred_xg = xg.predict(X_scaled)
with torch.no_grad():
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    pred_mlp = mlp(X_tensor).cpu().numpy().flatten()

stack_X = np.column_stack((pred_rf, pred_xg, pred_mlp))
pred_stack = stacker.predict(stack_X)

df['Predicted_SM'] = pred_stack

# Validation
r_stat, p_val = pearsonr(pred_stack, y_true)
rmse = np.sqrt(mean_squared_error(y_true, pred_stack))

print("\n" + "="*50)
print("🎯 ISMN/SCAN IN-SITU PHYSICAL VALIDATION RESULTS")
print("="*50)
print(f"Total Physical Probes Tested : {len(df)}")
print(f"Pearson Correlation (r)      : {r_stat:.4f}")
print(f"Statistical P-Value          : {p_val:.2e}")
print(f"Root Mean Square Error       : {rmse:.4f} m³/m³")
print("==================================================")

plt.figure(figsize=(10, 6))
sns.regplot(
    x=df['Predicted_SM'], 
    y=df['Ground_Truth_SM'],
    scatter_kws={'alpha': 0.7, 's': 50, 'color': '#00e5ff'},
    line_kws={'color': '#ff4081', 'linewidth': 2}
)

plt.title(f'Point-to-Pixel Physical Ground Validation (US SCAN Network)\nPearson r = {r_stat:.3f} | RMSE = {rmse:.3f}', fontsize=14, fontweight='bold', color='white')
plt.xlabel('AI Predicted Volumetric Soil Moisture ($m^3/m^3$)', color='white')
plt.ylabel('Physical Metal Probe Measured Moisture ($m^3/m^3$)', color='white')

plt.gca().set_facecolor('#282c34')
plt.gcf().patch.set_facecolor('#1e2128')
plt.tick_params(colors='white')
plt.grid(True, linestyle=':', alpha=0.3, color='grey')

plt.tight_layout()
plt.savefig('Figure_SCAN_Physical_Validation.png', dpi=300, facecolor='#1e2128')
print("✅ Saved Dark-Mode Validation Plot to Figure_SCAN_Physical_Validation.png")
