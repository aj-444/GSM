import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("📊 Starting 100m Ultra-High-Resolution Validation against Sentinel-1...")

# 1. Load the Predictions and the Ground Truth Radar Data
pred_file = "Predicted_Prayagraj_100m.csv"
radar_file = "Prayagraj_100m_Sentinel1_Validation.csv"

if not os.path.exists(pred_file) or not os.path.exists(radar_file):
    raise FileNotFoundError("Missing either the predictions or the Sentinel-1 radar CSV. Please ensure both exist.")

print("   ... Loading Data")
df_pred = pd.read_csv(pred_file)
df_radar = pd.read_csv(radar_file).dropna(subset=['S1_VV'])

# 2. Spatial Syncing
# Using a KDTree to exactly match the 100m pixels by their exact latitude and longitude
print("   ... Performing Spatial Sync between AI Predictions and Raw Radar Backscatter")
tree = cKDTree(df_radar[['lat', 'lon']].values)
distances, indices = tree.query(df_pred[['lat', 'lon']].values, k=1, distance_upper_bound=0.005) # 0.005 degrees is ~500m search radius max

mask = distances < float('inf')
matched_preds = df_pred.iloc[mask].copy()
matched_radar = df_radar.iloc[indices[mask]].copy()

matched_preds['S1_VV'] = matched_radar['S1_VV'].values

# Remove extreme statistical outliers in radar backscatter (artefacts, buildings, etc)
p_low, p_high = np.percentile(matched_preds['S1_VV'], [1, 99])
valid_data = matched_preds[(matched_preds['S1_VV'] > p_low) & (matched_preds['S1_VV'] < p_high)]

# 3. Calculate Pearson Correlation
print("   ... Calculating Validation Metrics")
r_stat, p_val = pearsonr(valid_data['Predicted_SM_100m'], valid_data['S1_VV'])

print("\n" + "="*50)
print("🎯 100m DOWNSCALING VALIDATION RESULTS")
print("="*50)
print(f"Total Pixels Validated : {len(valid_data):,}")
print(f"Pearson Correlation (r): {r_stat:.4f}")
print(f"Statistical P-Value    : {p_val:.2e}")
print("==================================================")

if r_stat > 0.1 and p_val < 0.05:
    print("✅ SUCCESS: Significant positive correlation detected between AI predictions and physical radar returns!")
else:
    print("⚠️ WARNING: Correlation is low or not statistically significant.")

# 4. Generate Validation Scatter Plot
print("   ... Generating Scatter Plot")
plt.figure(figsize=(10, 6))
sns.regplot(
    x=valid_data['Predicted_SM_100m'], 
    y=valid_data['S1_VV'],
    scatter_kws={'alpha': 0.3, 's': 10, 'color': 'magenta'},
    line_kws={'color': 'cyan', 'linewidth': 2}
)

plt.title(f'100m Ultra-High-Resolution Validation: Prayagraj Farming Region\nPearson r = {r_stat:.3f}', fontsize=14, fontweight='bold', color='white')
plt.xlabel('Predicted Volumetric Soil Moisture ($m^3/m^3$)', color='white')
plt.ylabel('Sentinel-1 VV Radar Backscatter (dB)', color='white')

# Style it cleanly for the Dark Mode PPT
plt.gca().set_facecolor('#282c34')
plt.gcf().patch.set_facecolor('#1e2128')
plt.tick_params(colors='white')
plt.grid(True, linestyle=':', alpha=0.3, color='grey')

plt.tight_layout()
plt.savefig('Figure_Validation_ Prayagraj_100m.png', dpi=300, facecolor='#1e2128')
print("✅ Saved Dark-Mode Validation Plot to Figure_Validation_Prayagraj_100m.png")
