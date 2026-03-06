import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("🚀 Starting 100m Ultra-High-Resolution Downscaling Inference for Prayagraj...")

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

# 2. Check for the massive 100m CSV
csv_file = "Prayagraj_100m_2026.csv"
if not os.path.exists(csv_file):
    raise FileNotFoundError(f"Missing {csv_file}! Extract it from Earth Engine and upload it here.")

# 3. Load Data & Ensure Column Orders
print(f"   ... Processing {csv_file}")
df = pd.read_csv(csv_file)
df = df.dropna()

features = joblib.load('features_list.pkl')

# Ensure no columns are missing
for f in features:
    if f not in df.columns:
        raise ValueError(f"Missing feature column: {f}")

X = df[features]

# 4. Load Models and Scaler
print("   ... Loading Models and Scalers")
scaler = joblib.load('scaler_spatial.pkl')
rf = joblib.load('model_rf_spatial.pkl')
xg = joblib.load('model_xgb_spatial.pkl')
stacker = joblib.load('model_stacker_spatial.pkl')

mlp = SoilMoistureNN(input_dim=len(features)).to(device)
mlp.load_state_dict(torch.load('model_mlp_spatial.pth', map_location=device))
mlp.eval()

# 5. Scale & Predict 
X_scaled = scaler.transform(X)

print("   ... Running Base Models (XGBoost, RF, MLP) on ~40,000 pixels")
pred_rf = rf.predict(X_scaled)
pred_xg = xg.predict(X_scaled)

with torch.no_grad():
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    pred_mlp = mlp(X_tensor).cpu().numpy().flatten()

# 6. Final Stacking Meta-Model
stack_X = np.column_stack((pred_rf, pred_xg, pred_mlp))
pred_stack = stacker.predict(stack_X)

# Assign predictions back to dataframe for mapping
df['Predicted_SM_100m'] = pred_stack
df.to_csv("Predicted_Prayagraj_100m.csv", index=False)
print(f"      ✅ Generated {len(pred_stack)} ultra-dense predictions. Saved to Predicted_Prayagraj_100m.csv")

# 7. Generate Field-Level 100m Heatmap
print("   ... Generating 100m Spatial Heatmap")
plt.figure(figsize=(10, 8))
plt.scatter(df['lon'], df['lat'], c=df['Predicted_SM_100m'], cmap='viridis_r', s=8, alpha=0.9, marker='s')
plt.colorbar(label='Predicted Volumetric Soil Moisture ($m^3/m^3$)')
plt.title('100m Single-Field Downscaling: Prayagraj Farming Region (Jan 2026)', fontsize=14, fontweight='bold')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.grid(True, linestyle=':', alpha=0.5)

# Equal aspect ratio ensures no stretching
plt.gca().set_aspect('equal', adjustable='box') 
plt.tight_layout()
plt.savefig('Map_Prayagraj_100m.png', dpi=300)
print("   ... Saved Map_Prayagraj_100m.png")

print("🎯 100m DOWNSCALING COMPLETE! Drag the high-res map onto your presentation's Slide 9.")
