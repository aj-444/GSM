import pandas as pd
import numpy as np
import ee
import math
import os

print("🌍 Initializing Earth Engine for Point-to-Pixel Extraction...")
try:
    ee.Initialize()
except Exception as e:
    print("⚠️ Please authenticate Earth Engine first: earthengine authenticate")
    raise e

csv_file = "SCAN_GroundTruth_June2024.csv"
if not os.path.exists(csv_file):
    raise FileNotFoundError(f"Missing {csv_file}")
    
df = pd.read_csv(csv_file)
print(f"   ... Loaded {len(df)} physical ground truth readings.")

extracted_data = []
print("   ... Querying Google Earth Engine Servers for exact Point Covariates")
print("   ... (This may take 1-2 minutes depending on network speed)")

# Pre-define static images to speed up looping
elev_img = ee.Image('CGIAR/SRTM90_V4').select('elevation')
slope_img = ee.Terrain.slope(elev_img)
clay_img = ee.Image("OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02").select('b0')
sand_img = ee.Image("OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02").select('b0')

for index, row in df.iterrows():
    lat = row['lat']
    lon = row['lon']
    date_str = row['Date']
    target_date = ee.Date(date_str)
    
    pt = ee.Geometry.Point([lon, lat])
    
    start_3d = target_date.advance(-3, 'day')
    start_7d = target_date.advance(-7, 'day')
    
    # Meteorology
    temp = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(target_date, target_date.advance(1, 'day')).select('temperature_2m').mean().subtract(273.15).rename('temp')
    temp_3day = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start_3d, target_date).select('temperature_2m').mean().subtract(273.15).rename('temp_3day')
    
    rain = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(target_date, target_date.advance(1, 'day')).select('precipitation').sum().rename('rain')
    rain_3d = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(start_3d, target_date).select('precipitation').sum().rename('rain_3day')
    rain_7d = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(start_7d, target_date).select('precipitation').sum().rename('rain_7day')
    
    # MODIS NDVI (Using MODIS instead of Sentinel-2 here to guarantee we always get a non-cloud-masked reading across the 5 US states)
    ndvi = ee.ImageCollection("MODIS/061/MOD13A1").filterDate(target_date.advance(-16, 'day'), target_date.advance(16, 'day')).select('NDVI').median().multiply(0.0001).rename('ndvi')
    
    stack = ee.Image.cat([
        elev_img.rename('elevation'), 
        slope_img.rename('slope'), 
        clay_img.rename('clay'), 
        sand_img.rename('sand'), 
        temp, temp_3day, rain, rain_3d, rain_7d, ndvi
    ])
    
    try:
        # Extract the covariate values at this exact [lon, lat] point
        val = stack.reduceRegion(reducer=ee.Reducer.first(), geometry=pt, scale=1000).getInfo()
        
        # Add cyclical time math locally
        date_obj = pd.to_datetime(date_str)
        doy = date_obj.dayofyear
        month = date_obj.month
        
        val['doy_sin'] = math.sin(2 * math.pi * doy / 365.25)
        val['doy_cos'] = math.cos(2 * math.pi * doy / 365.25)
        val['month_sin'] = math.sin(2 * math.pi * month / 12.0)
        val['month_cos'] = math.cos(2 * math.pi * month / 12.0)
        
        val['lat'] = lat
        val['lon'] = lon
        val['Date'] = date_str
        val['station_id'] = row['station_id']
        val['Ground_Truth_SM'] = row['Ground_Truth_SM']
        
        extracted_data.append(val)
        
        if (index + 1) % 10 == 0 or index == 0:
            print(f"      [{index+1}/{len(df)}] Extracted covariates for Station {row['station_id']} on {date_str}")
    except Exception as e:
        print(f"      [!] Failed GEE extraction for Station {row['station_id']} {date_str}: {e}")

if extracted_data:
    df_out = pd.DataFrame(extracted_data)
    # Drop rows where clouds or satellite errors resulted in NaN features
    df_out = df_out.dropna() 
    df_out.to_csv("SCAN_Extracted_Features.csv", index=False)
    print("\n" + "="*50)
    print(f"✅ Extracted complete AI feature stack for {len(df_out)} target points.")
    print("Saved strictly to 'SCAN_Extracted_Features.csv'")
    print("="*50)
else:
    print("❌ Extraction failed.")
