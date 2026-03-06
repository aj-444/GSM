import pandas as pd
import numpy as np
import os
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import ee

print("📊 Starting 2026 High-Resolution Validation against Sentinel-1...")

# FIX FOR LIGHTNING AI:
if 'GOOGLE_CLOUD_PROJECT' in os.environ:
    del os.environ['GOOGLE_CLOUD_PROJECT']

# Initialize EE to pull ground truth (if not already local)
try:
    # IMPORTANT: Replace 'ee-yourusername' with your actual Google Cloud Project ID
    ee.Initialize(project='ee-yourusername')
except Exception as e:
    print("⚠️ Please authenticate Earth Engine first: earthengine authenticate")
    raise e

if not os.path.exists("Predicted_India_2026_10km.csv") or not os.path.exists("Predicted_India_2026_1km.csv"):
    raise FileNotFoundError("Run 10_2026_inference.py FIRST to generate the prediction grids!")

# Load predictions
df_10km = pd.read_csv("Predicted_India_2026_10km.csv")
df_1km = pd.read_csv("Predicted_India_2026_1km.csv")

TARGET_DATE = '2026-01-15'

def export_s1_truth(prediction_df, resolution_km):
    """ Dynamically pulls Sentinel-1 truth for the specific points in the prediction dataframe using Earth Engine. """
    print(f"\n   ... Fetching Sentinel-1 Ground Truth for {resolution_km}km coordinates via GEE...")
    
    # We will query S1 the week before/after to ensure coverage due to orbit revisit times
    ee_date = ee.Date(TARGET_DATE)
    s1_collection = ee.ImageCollection('COPERNICUS/S1_GRD') \
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')) \
        .filter(ee.Filter.eq('instrumentMode', 'IW')) \
        .filterDate(ee_date.advance(-5, 'day'), ee_date.advance(5, 'day')) \
        .select('VV')
        
    # Mosaic the images
    s1_image = s1_collection.mean()
    
    # Convert prediction DF back into an Earth Engine Feature Collection to sample the image
    features = []
    # Batch size it to avoid GEE memory limits on 30k points. Take top 5000 for validation.
    sample_df = prediction_df.sample(n=min(5000, len(prediction_df)), random_state=42)
    
    for idx, row in sample_df.iterrows():
        geom = ee.Geometry.Point([row['lon'], row['lat']])
        f = ee.Feature(geom, {'Predicted_SMAP': row['Predicted_SMAP'], 'point_id': idx})
        features.append(f)
        
    fc = ee.FeatureCollection(features)
    
    print("   ... Sampling S1 Array. This takes a moment...")
    sampled = s1_image.sampleRegions(
        collection=fc,
        scale=resolution_km * 1000,
        geometries=True
    )
    
    # Extract back to Python
    res = sampled.getInfo()['features']
    out_rows = []
    for f in res:
        props = f['properties']
        if 'VV' in props and props['VV'] is not None:
            out_rows.append({
                'Predicted_SMAP': props['Predicted_SMAP'],
                'VV': props['VV'],
                'lon': f['geometry']['coordinates'][0],
                'lat': f['geometry']['coordinates'][1]
            })
            
    df_truth = pd.DataFrame(out_rows)
    print(f"   ... ✅ Retrieved {len(df_truth)} valid Sentinel-1 coordinates.")
    return df_truth

def validate_and_plot(df_truth, resolution_title, filename):
    if len(df_truth) < 10:
        print(f"   ⚠️ Not enough coincident Sentinel-1 data for {resolution_title}.")
        return
        
    corr, p_value = pearsonr(df_truth['Predicted_SMAP'], df_truth['VV'])
    print(f"📊 {resolution_title} VALIDATION RESULTS:")
    print(f"   Points: {len(df_truth)}")
    print(f"   Pearson r (Soil Moisture vs S1 VV): {corr:.4f} (p={p_value:.4e})")

    # Scatter Plot
    plt.figure(figsize=(10, 6))
    sns.regplot(x=df_truth['Predicted_SMAP'], y=df_truth['VV'], 
                scatter_kws={'alpha':0.4, 's':15, 'color':'indigo', 'edgecolor':'none'}, line_kws={'color':'orange', 'lw':2})
    plt.title(f"Independent 2026 Validation: {resolution_title}\nPearson r = {corr:.3f}", fontsize=14)
    plt.xlabel("Predicted Volumetric Soil Moisture ($m^3/m^3$)", fontsize=12)
    plt.ylabel("Sentinel-1 VV Backscatter (dB)", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# Evaluate both scales
df_truth_10km = export_s1_truth(df_10km, resolution_km=10)
if len(df_truth_10km) > 0:
    df_truth_10km.to_csv('Validation_2026_Data_10km.csv', index=False)
    validate_and_plot(df_truth_10km, "10km Downscaled Resolution", "Figure_Validation_2026_10km.png")

df_truth_1km = export_s1_truth(df_1km, resolution_km=1)
if len(df_truth_1km) > 0:
    df_truth_1km.to_csv('Validation_2026_Data_1km.csv', index=False)
    validate_and_plot(df_truth_1km, "1km Ultra-High Resolution", "Figure_Validation_2026_1km.png")

print("✅ Validation complete. Plots saved.")
