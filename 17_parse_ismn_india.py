import zipfile
import pandas as pd

print("🇮🇳 Parsing ISMN Ground-Truth Data for India...")

zip_path = "Data_separate_files_header_19660501_20260304_13180_VLfe_20260304.zip"
all_data = []

with zipfile.ZipFile(zip_path, 'r') as z:
    for filename in z.namelist():
        if '_sm_' in filename and filename.endswith('.stm'):
            print(f"   -> Processing: {filename.split('/')[-1]}")
            
            content = z.read(filename).decode('utf-8')
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            
            if not lines: 
                continue
            
            # The ISMN Header format for these CEOP/Separate files has the lat/lon on the very first line
            # Example: IIT_KANPUR IIT_KANPUR IITK_Airstrip   26.51881 80.23303
            header_parts = lines[0].split()
            if len(header_parts) >= 5:
                lat = float(header_parts[3])
                lon = float(header_parts[4])
            else:
                continue
                
            # The data lines start immediately after the metadata block and look like:
            # 2011/06/16 13:00 0.179 G M
            for line in lines[1:]:
                parts = line.split()
                if len(parts) >= 4 and '/' in parts[0] and ':' in parts[1]:
                    date = parts[0].replace('/', '-')
                    try:
                        sm_val = float(parts[2])
                    except ValueError:
                        continue
                        
                    flag = parts[3]
                    
                    # ISMN flag 'G' means Good. Everything else is broken/suspect.
                    if flag == 'G' and sm_val >= 0:
                        all_data.append({
                            'station_id': 'IIT_Kanpur',
                            'Date': date,
                            'lat': lat,
                            'lon': lon,
                            'Ground_Truth_SM': sm_val
                        })

if all_data:
    df = pd.DataFrame(all_data)
    # ISMN often records hourly or sub-hourly. We group by Date to get the Daily Mean for our AI.
    df_daily = df.groupby(['station_id', 'Date', 'lat', 'lon'], as_index=False).mean()
    
    # Sort chronologically
    df_daily = df_daily.sort_values(by='Date')
    
    print(f"\n✅ Total Valid Indian Ground Probe Readings Extracted: {len(df_daily)}")
    
    min_date = df_daily['Date'].min()
    max_date = df_daily['Date'].max()
    print(f"   Date Range: {min_date} to {max_date}")
    
    out_file = "ISMN_India_GroundTruth.csv"
    df_daily.to_csv(out_file, index=False)
    print(f"✅ Saved perfectly formatted data to {out_file}")
    
    print("\nNext: We will extract the exact Earth Engine covariates for these Indian coordinates!")
else:
    print("❌ Failed to parse any 'Good' quality data from the archive.")
