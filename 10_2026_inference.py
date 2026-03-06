import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("🚀 Starting 2026 Final Inference & Validation...")

# Define the PyTorch architecture so torch can deserialize the weights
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


# 1. Load the Model Suite
print("   ... Loading Models and Scalers")
rf  = joblib.load('model_rf_spatial.pkl')
xgb = joblib.load('model_xgb_spatial.pkl')
scaler = joblib.load('scaler_spatial.pkl')
meta_model = joblib.load('model_stacker_spatial.pkl')
features = joblib.load('features_list.pkl')

mlp = SoilMoistureNN(len(features))
mlp.load_state_dict(torch.load('model_mlp_spatial.pth', weights_only=True))
mlp.eval()

def infer_and_save(grid_csv, output_csv):
    """ Loads a GEE feature grid, scales it, passes it through the meta-model, and saves. """
    print(f"\n   ... Processing {grid_csv}")
    if not os.path.exists(grid_csv):
        print(f"   ⚠️ Skipping {grid_csv} (File not found. Did the GEE pull finish?)")
        return
        
    df_grid = pd.read_csv(grid_csv)
    # Drop NaNs that occur over ocean/borders
    df_grid = df_grid.dropna(subset=features).copy() 
    
    X_grid = df_grid[features].values
    
    # Base Predictions
    p_rf = rf.predict(X_grid)
    p_xgb = xgb.predict(X_grid)
    X_tensor = torch.tensor(scaler.transform(X_grid), dtype=torch.float32)
    with torch.no_grad():
        p_mlp = mlp(X_tensor).numpy().flatten()
        
    stack_grid = np.column_stack((p_rf, p_xgb, p_mlp))
    
    # Meta Prediction
    df_grid['Predicted_SMAP'] = meta_model.predict(stack_grid)
    
    # Save Output
    df_grid.to_csv(output_csv, index=False)
    print(f"   ... ✅ Generated {len(df_grid)} predictions. Saved to {output_csv}")
    return df_grid

# 2. Execute Inference
df_10km = infer_and_save('India_2026_10km.csv', 'Predicted_India_2026_10km.csv')
df_1km = infer_and_save('India_2026_1km.csv', 'Predicted_India_2026_1km.csv')

# 3. Optional: Map Plotting function
def plot_spatial_dist(df, title, filename):
    plt.figure(figsize=(10, 8))
    plt.scatter(df['lon'], df['lat'], c=df['Predicted_SMAP'], cmap='viridis', s=2, alpha=0.8)
    plt.colorbar(label='Predicted Volumetric Soil Moisture ($m^3/m^3$)')
    plt.title(title, fontsize=14)
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

if df_10km is not None:
    print("\n   ... Generating 10km Spatial Map")
    plot_spatial_dist(df_10km, '2026 India Soil Moisture (10km Downscaled)', 'Map_2026_10km.png')

if df_1km is not None:
    print("   ... Generating 1km Spatial Map")
    plot_spatial_dist(df_1km, '2026 India Soil Moisture (1km Ultra-High Res)', 'Map_2026_1km.png')

print("\n🏁 INFERENCE COMPLETE! (Note: Validation against Sentinel-1 happens in Script 11)")
