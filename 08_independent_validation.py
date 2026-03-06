import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns

print("🚀 Starting Final Independent Validation (Sentinel-1)...")

# 1. Load the August 15th 10km Grid Data
df_grid = pd.read_csv('Grid_Aug15_10km.csv')

# Add missing temporal engineered features (persistence assumption due to single-date grid)
df_grid['rain_3day'] = df_grid['rain'] * 3
df_grid['rain_7day'] = df_grid['rain'] * 7
df_grid['temp_3day'] = df_grid['temp']

# Add missing cyclical features (Aug 15 -> Month 8, DOY 227)
df_grid['month_sin'] = np.sin(2 * np.pi * 8 / 12)
df_grid['month_cos'] = np.cos(2 * np.pi * 8 / 12)
df_grid['doy_sin']   = np.sin(2 * np.pi * 227 / 365)
df_grid['doy_cos']   = np.cos(2 * np.pi * 227 / 365)

features = joblib.load('features_list.pkl')
# Handle potential NaN values from base grid
df_grid = df_grid.dropna(subset=features).copy()
X_grid = df_grid[features].values

# 2. Load Models
print("   ... Loading Models")
rf  = joblib.load('model_rf_spatial.pkl')
xgb = joblib.load('model_xgb_spatial.pkl')
scaler = joblib.load('scaler_spatial.pkl')
meta_model = joblib.load('model_stacker_spatial.pkl')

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

# 3. Predict over Grid
print("   ... Predicting Soil Moisture across India (10km Grid)")
p_rf = rf.predict(X_grid)
p_xgb = xgb.predict(X_grid)
X_tensor = torch.tensor(scaler.transform(X_grid), dtype=torch.float32)
with torch.no_grad():
    p_mlp = mlp(X_tensor).numpy().flatten()
stack_grid = np.column_stack((p_rf, p_xgb, p_mlp))

df_grid['Predicted_SMAP'] = meta_model.predict(stack_grid)

# 4. Spatial Join with Sentinel-1 Ground Truth
print("   ... Loading Sentinel-1 Ground Truth and matching locations")
df_s1 = pd.read_csv('Sentinel1_Validation_Aug15.csv')

# Use KDTree to find nearest 10km grid point for each Sentinel-1 measurement
tree = cKDTree(df_grid[['lat', 'lon']].values)
distances, indices = tree.query(df_s1[['lat', 'lon']].values, k=1)

# Filter out points that are too far (e.g., > 15km approx 0.15 deg) to ensure valid matchups
valid_idx = distances < 0.15
df_s1_valid = df_s1[valid_idx].copy()
matched_grid_indices = indices[valid_idx]

df_s1_valid['Downscaled_Predicted_SMAP'] = df_grid.iloc[matched_grid_indices]['Predicted_SMAP'].values

# 5. Correlation Analysis & Plotting
print("   ... Performing Correlation Analysis")
df_plot = df_s1_valid.dropna(subset=['VV', 'Downscaled_Predicted_SMAP'])

if len(df_plot) > 0:
    corr, p_value = pearsonr(df_plot['Downscaled_Predicted_SMAP'], df_plot['VV'])

    print(f"\n📊 VALIDATION RESULTS:")
    print(f"   Matched Points: {len(df_plot)}")
    print(f"   Pearson Correlation (r) with Sentinel-1 VV: {corr:.4f} (p-value: {p_value:.4e})")

    # 6. Scatter Plot
    plt.figure(figsize=(10, 6))
    sns.regplot(x=df_plot['Downscaled_Predicted_SMAP'], y=df_plot['VV'], 
                scatter_kws={'alpha':0.3, 's':10, 'color':'blue', 'edgecolor': 'none'}, line_kws={'color':'red', 'lw':2})
    plt.title(f"Independent Validation: Sentinel-1 VV Backscatter vs. Predicted Soil Moisture\nPearson r = {corr:.3f}", fontsize=14)
    plt.xlabel("Predicted Volumetric Soil Moisture ($m^3/m^3$)", fontsize=12)
    plt.ylabel("Sentinel-1 VV Backscatter (dB)", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig('Figure_Sentinel1_Validation.png', dpi=300)
    plt.close()
    print("✅ SUCCESS: Independent Validation Plot Saved.")
else:
    print("⚠️ WARNING: No valid points matched between the grid and Sentinel-1 data within the distance threshold.")

print("🏁 PIPELINE REBUILD COMPLETE!")
