import pandas as pd
import requests
import io
import os

print("🌍 Initializing Phase 4: Global In-Situ Ground Validation...")
print("   ... Establishing connection to the United States USDA SCAN (Soil Climate Analysis Network)")

# We are testing 5 completely distinct agricultural/climate zones across the USA
stations = {
    '2078': {'name': 'Mahal, Alabama', 'lat': 34.28, 'lon': -86.18, 'state': 'AL'},
    '2001': {'name': 'Adams Ranch, New Mexico', 'lat': 34.25, 'lon': -105.97, 'state': 'NM'},
    '2015': {'name': 'Watkinsville, Georgia', 'lat': 33.87, 'lon': -83.43, 'state': 'GA'},
    '2089': {'name': 'Chetco, Oregon', 'lat': 42.18, 'lon': -124.08, 'state': 'OR'},
    '2036': {'name': 'Glacial Ridge, Minnesota', 'lat': 47.68, 'lon': -96.38, 'state': 'MN'}
}

# The AI Model was originally trained generally. 
# We will validate it on completely unseen temporally and spatially displaced data (June 2024).
start_date = "2024-06-01"
end_date = "2024-06-30"

all_data = []

print(f"   ... Pulling raw 5cm depth physical Metal Dielectric Probe data for {start_date} to {end_date}")

for station_id, meta in stations.items():
    state = meta['state']
    # USDA AWDB custom CSV report generator URL
    # SMS:-2:value = Volumetric Soil Moisture Percent at 2 inches (5cm) depth
    url = f"https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/customSingleStationReport/daily/{station_id}:{state}:SCAN%7Cid=%22%22%7Cname/{start_date},{end_date}/SMS:-2:value"
    
    print(f"      -> Downloading Station {station_id} ({meta['name']})")
    try:
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            # The USDA CSV starts with standard metadata comment lines starting with '#'
            lines = [line for line in response.text.split('\n') if not line.startswith('#') and line.strip()]
            
            if len(lines) > 1:
                # Read into pandas
                df = pd.read_csv(io.StringIO('\n'.join(lines)))
                
                # The columns are usually 'Date' and the sensor value
                df.columns = ['Date', 'Ground_Truth_SM_pct']
                
                # The AWS SCAN network returns volumetric water content as a Percentage (e.g. 15.0 = 15%).
                # Our AI natively predicts Absolute Volumetric (e.g. 0.15 = 15%). We must divide by 100 to match.
                df['Ground_Truth_SM'] = df['Ground_Truth_SM_pct'] / 100.0 
                
                # Standardize
                df['station_id'] = station_id
                df['lat'] = meta['lat']
                df['lon'] = meta['lon']
                
                all_data.append(df[['station_id', 'Date', 'lat', 'lon', 'Ground_Truth_SM']])
            else:
                print(f"      [!] No valid data rows found for {meta['name']} in this date range.")
        else:
            print(f"      [!] HTTP Error {response.status_code} for {meta['name']}")
    except Exception as e:
        print(f"      [!] Failed to fetch {station_id}: {e}")

if all_data:
    final_df = pd.concat(all_data, ignore_index=True)
    # Drop NaNs where the physical sensor probe was broken or offline that day
    final_df = final_df.dropna(subset=['Ground_Truth_SM'])
    
    output_filename = "SCAN_GroundTruth_June2024.csv"
    final_df.to_csv(output_filename, index=False)
    
    print("\n" + "="*50)
    print("✅ ACQUISITION SUCCESSFUL")
    print("="*50)
    print(f"Downloaded exactly {len(final_df)} physical probe readings across 5 separate US States.")
    print(f"File proudly saved as '{output_filename}'")
    print("\nNext Step: Run the Earth Engine script to extract satellite covariates for these exact coordinates!")
else:
    print("\n❌ Failed to download any data. Ensure you have internet access and the USDA servers are online.")
