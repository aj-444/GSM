import ee
import pandas as pd
import numpy as np
import datetime

import os

# ==========================================
# 1. Initialize Earth Engine Server
# ==========================================
print("🌍 Initializing Google Earth Engine...")

# FIX FOR LIGHTNING AI:
# Lightning AI injects its own "lightning-ai-prod" GCP project into the environment.
# We must delete this variable so Earth Engine uses your personal authenticated account instead.
if 'GOOGLE_CLOUD_PROJECT' in os.environ:
    del os.environ['GOOGLE_CLOUD_PROJECT']

try:
    ee.Initialize()
except Exception as e:
    print("⚠️ Please authenticate Earth Engine first by running 'earthengine authenticate' in your terminal.")
    raise e

TARGET_DATE = '2026-01-15'
N_POINTS = 30000

print(f"📅 Target Validation Date: {TARGET_DATE}")
date_obj = datetime.datetime.strptime(TARGET_DATE, '%Y-%m-%d')
doy = date_obj.timetuple().tm_yday
month = date_obj.month

# Feature Calculation
doy_sin = np.sin(2 * np.pi * doy / 365.25)
doy_cos = np.cos(2 * np.pi * doy / 365.25)
month_sin = np.sin(2 * np.pi * month / 12.0)
month_cos = np.cos(2 * np.pi * month / 12.0)

ee_target_date = ee.Date(TARGET_DATE)
ee_start_3d = ee_target_date.advance(-3, 'day')
ee_start_7d = ee_target_date.advance(-7, 'day')

india_fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq('ADM0_NAME', 'India'))
india_geom = india_fc.geometry()

print("🛰️ Assembling Satellite Image Stack...")

# 1. Topography: SRTM
elev = ee.Image('CGIAR/SRTM90_V4').select('elevation')
slope = ee.Terrain.slope(elev).rename('slope')

# 2. Soil Statics: OpenLandMap
clay = ee.Image("OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02").select('b0').rename('clay')
sand = ee.Image("OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02").select('b0').rename('sand')

# 3. Meteorology: ERA5 (Temperature in K to C) and CHIRPS/GPM (Rain in mm)
temp_img = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR") \
    .filterDate(ee_target_date, ee_target_date.advance(1, 'day')) \
    .select('temperature_2m') \
    .mean().subtract(273.15).rename('temp')

temp_3d_img = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR") \
    .filterDate(ee_start_3d, ee_target_date) \
    .select('temperature_2m') \
    .mean().subtract(273.15).rename('temp_3day')

rain_img = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY") \
    .filterDate(ee_target_date, ee_target_date.advance(1, 'day')) \
    .select('precipitation') \
    .sum().rename('rain')

rain_3d_img = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY") \
    .filterDate(ee_start_3d, ee_target_date) \
    .select('precipitation') \
    .sum().rename('rain_3day')

rain_7d_img = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY") \
    .filterDate(ee_start_7d, ee_target_date) \
    .select('precipitation') \
    .sum().rename('rain_7day')

# 4. Vegetation: MODIS NDVI (Scaled by 0.0001)
ndvi_img = ee.ImageCollection("MODIS/061/MOD13A2") \
    .filterDate(ee_target_date.advance(-16, 'day'), ee_target_date.advance(16, 'day')) \
    .select('NDVI') \
    .mean().multiply(0.0001).rename('ndvi')

# Stack all predictors
stack = ee.Image.cat([
    elev, slope, clay, sand, temp_img, temp_3d_img, rain_img, rain_3d_img, rain_7d_img, ndvi_img
])

# Add Latitude & Longitude pixel coordinates explicitly
lonlat = ee.Image.pixelLonLat()
lat_img = lonlat.select('latitude').rename('lat')
lon_img = lonlat.select('longitude').rename('lon')
stack = stack.addBands([lat_img, lon_img])

def extract_points(scale_meters, output_filename):
    print(f"🎯 Generating {N_POINTS} Random Points over India at {scale_meters/1000}km resolution...")
    # Generate random coordinates
    random_pts = ee.FeatureCollection.randomPoints(region=india_geom, points=N_POINTS, seed=42)
    
    # Extract values from image stack
    print("   ... Sampling satellite data array. This may take 1-3 minutes...")
    sampled = stack.sampleRegions(
        collection=random_pts,
        scale=scale_meters,
        geometries=True,
        tileScale=16
    )
    
    # Convert Random Points to a List to overcome the 5000 element limit in getInfo()
    feats_list = sampled.toList(N_POINTS)
    
    # Process in batches of 5000
    batch_size = 5000
    rows = []
    
    for i in range(0, N_POINTS, batch_size):
        print(f"   ... Downloading batch {i} to {i+batch_size}...")
        try:
            batch = ee.FeatureCollection(feats_list.slice(i, i + batch_size))
            batch_data = batch.getInfo()['features']
            for f in batch_data:
                rows.append(f['properties'])
        except Exception as e:
            # If a batch fails (e.g. fewer points than N_POINTS actually generated), we break
            break
            
    df = pd.DataFrame(rows)
    # Add scalar cyclical features
    df['doy_sin'] = doy_sin
    df['doy_cos'] = doy_cos
    df['month_sin'] = month_sin
    df['month_cos'] = month_cos
    
    # Save
    df.to_csv(output_filename, index=False)
    print(f"✅ Saved {len(df)} points to {output_filename}")

# Run for both resolutions
extract_points(scale_meters=10000, output_filename='India_2026_10km.csv')
extract_points(scale_meters=1000, output_filename='India_2026_1km.csv')

print("🏁 GEE Data Pull Complete!")
