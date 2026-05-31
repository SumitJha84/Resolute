import ee
import os
import requests
import pandas as pd
from datetime import datetime

# Initialize Earth Engine
try:
    ee.Initialize(project='polished-engine-473609-p6')
except Exception as e:
    print(f"Error initializing Earth Engine: {e}")
    print("Please ensure your project ID is correct and you have run 'earthengine authenticate'.")
    exit()

def get_image_date(image):
    """Extracts the exact capture date from an EE image."""
    return ee.Date(image.get('system:time_start')).format('yyyyMMdd').getInfo()

def get_cloud_pct(image):
    """Extracts the exact cloud percentage from GEE metadata and rounds to 2 digits."""
    return round(image.get('CLOUDY_PIXEL_PERCENTAGE').getInfo(), 2)

def download_patch(image, aoi, filename, output_dir):
    """Downloads an image patch directly to local storage."""
    url = image.getDownloadURL({
        'scale': 10,
        'region': aoi,
        'format': 'GEO_TIFF'
    })
    
    response = requests.get(url)
    
    # Check if Google gave us a valid response
    if response.status_code != 200:
        print(f"Failed to fetch {filename}. Error: {response.text}")
        return False
        
    # Save the raw .tif file directly
    final_path = os.path.join(output_dir, filename)
    try:
        with open(final_path, 'wb') as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"Error saving {filename}: {e}")
        return False

def main(lat, lon, location_id, year="2023", max_days_apart=30):
    # Setup Directories & CSV
    base_dir = os.path.join("dataset", "cloud_removal")
    train_cloudy = os.path.join(base_dir, "train", "cloudy")
    train_clear = os.path.join(base_dir, "train", "clear")
    csv_path = os.path.join(base_dir, "metadata.csv") 
    
    os.makedirs(train_cloudy, exist_ok=True)
    os.makedirs(train_clear, exist_ok=True)
    
    # Define AOI (3km x 3km box)
    point = ee.Geometry.Point([lon, lat])
    aoi = point.buffer(1500).bounds()
    
    print(f"\n--- Starting Automated Data Collection for {location_id} ({year}) ---")
    
    # Fetch Sentinel-2 Collection
    s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
        .filterBounds(aoi) \
        .filterDate(f'{year}-01-01', f'{year}-12-31')
        
    # Cloudy inputs: Between 20% and 70% cloud cover
    cloudy_pool = s2.filter(ee.Filter.And(
        ee.Filter.gte('CLOUDY_PIXEL_PERCENTAGE', 20),
        ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 70)
    )).getInfo()['features']
    
    # Clear ground truths: Below 5% cloud cover
    clear_pool = s2.filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5)).getInfo()['features']
    
    print(f"Found {len(cloudy_pool)} cloudy candidates (20-70%) and {len(clear_pool)} clear candidates (<5%).")
    
    # Load existing metadata to append data
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        current_id = df['id'].max() if not df.empty else 0
    else:
        df = pd.DataFrame(columns=['id', 'tile_id', 'date', 'filename', 'path', 'source', 'cloud_pct', 'cloud_mask_path', 'paired_id', 'notes'])
        current_id = 0

    pairs_found = 0

    # Pairing Logic
    for cloudy_feat in cloudy_pool:
        cloudy_ee_img = ee.Image(cloudy_feat['id'])
        c_date_str = get_image_date(cloudy_ee_img)
        c_date_obj = datetime.strptime(c_date_str, '%Y%m%d')
        c_cloud_pct_dynamic = get_cloud_pct(cloudy_ee_img)
        
        best_clear_img = None
        min_days_diff = 999
        
        # Find the closest clear image in time
        for clear_feat in clear_pool:
            clear_ee_img = ee.Image(clear_feat['id'])
            cl_date_str = get_image_date(clear_ee_img)
            cl_date_obj = datetime.strptime(cl_date_str, '%Y%m%d')
            
            days_diff = abs((c_date_obj - cl_date_obj).days)
            
            if days_diff < min_days_diff and days_diff <= max_days_apart:
                min_days_diff = days_diff
                best_clear_img = clear_ee_img
                
        # Download and Document the Pair
        if best_clear_img:
            cl_date_str = get_image_date(best_clear_img)
            cl_cloud_pct_dynamic = get_cloud_pct(best_clear_img)
            
            print(f"\n[Match Found] Location: {location_id}")
            print(f"  > Cloudy: {c_date_str} (Cloud Pct: {c_cloud_pct_dynamic}%)")
            print(f"  > Clear:  {cl_date_str} (Cloud Pct: {cl_cloud_pct_dynamic}%)")
            print(f"  > Temporal Gap: {min_days_diff} days")
            
            cloudy_rgb_name = f"{location_id}_{c_date_str}_RGB_{int(c_cloud_pct_dynamic)}.tif"
            cloudy_mask_name = f"{location_id}_{c_date_str}_QA60_{int(c_cloud_pct_dynamic)}.tif"
            clear_rgb_name = f"{location_id}_{cl_date_str}_RGB_{int(cl_cloud_pct_dynamic)}.tif"
            
            print("  > Downloading patches...")

            # ─────────────────────────────────────────────────────────────
            # CONTRAST STRETCH — converting raw reflectance to 8-bit RGB
            # ─────────────────────────────────────────────────────────────
            #
            # WHY THIS IS NEEDED:
            #   Sentinel-2 Level-2A (S2_SR_HARMONIZED) stores surface
            #   reflectance as 16-bit integers scaled by 10,000.
            #     reflectance = DN / 10000
            #   So a pixel with DN=3000 → 30% reflectance, DN=10000 → 100%.
            #
            #   If we download the raw bands and later cast to uint8:
            #     uint8 range = [0, 255]
            #     raw DN range = [0, ~10000]
            #   Values above 255 overflow / get clipped to 0 → BLACK IMAGE.
            #
            # THE FIX — ee.Image.visualize():
            #   .visualize(min=0, max=3000, bands=['B4','B3','B2']) tells
            #   Google's server to apply a LINEAR CONTRAST STRETCH before
            #   returning the pixels.  The math is:
            #
            #     output_8bit = clamp((DN - min) / (max - min), 0, 1) × 255
            #
            #   With min=0, max=3000:
            #     DN=0    →  (0/3000)    × 255 =   0   (black)
            #     DN=1500 →  (1500/3000) × 255 = 127.5 (midtone)
            #     DN=3000 →  (3000/3000) × 255 = 255   (white)
            #     DN>3000 →  clipped to 255             (saturated)
            #
            # WHY CAP AT 3000 (NOT 10000)?
            #   Most land surfaces (vegetation, soil, urban, water) have
            #   reflectance values well below 30% (DN < 3000).  Using
            #   max=10000 would compress 99% of the useful dynamic range
            #   into the bottom quarter of the 0-255 scale, producing a
            #   very dark, low-contrast image.  3000 is the standard ESA
            #   recommended visualization cap for true-colour Sentinel-2.
            #
            # The result is a 3-band, 8-bit GeoTIFF (0-255) — exactly what
            # our PyTorch data loaders and torchvision.transforms expect.
            # ─────────────────────────────────────────────────────────────

            vis_params = {
                'min': 0,       # Map DN=0 → pixel value 0 (black)
                'max': 3000,    # Map DN=3000 → pixel value 255 (white)
                'bands': ['B4', 'B3', 'B2'],  # True-colour RGB (Red, Green, Blue)
            }

            # Apply the contrast stretch on Google's servers (returns 8-bit RGB).
            cloudy_rgb_vis = cloudy_ee_img.visualize(**vis_params)
            clear_rgb_vis  = best_clear_img.visualize(**vis_params)

            # Download the stretched 8-bit RGB images.
            success_1 = download_patch(cloudy_rgb_vis, aoi, cloudy_rgb_name, train_cloudy)

            # CRITICAL: QA60 must remain RAW (unsigned 16-bit bitmask).
            # It encodes cloud/cirrus flags as bit-10 and bit-11 — applying
            # .visualize() would destroy the bitmask semantics.
            success_2 = download_patch(cloudy_ee_img.select('QA60'), aoi, cloudy_mask_name, train_cloudy)

            # Download the clear ground-truth as stretched 8-bit RGB.
            success_3 = download_patch(clear_rgb_vis, aoi, clear_rgb_name, train_clear)
            
            if success_1 and success_2 and success_3:
                # Update IDs for relational database matching
                cloudy_id = current_id + 1
                clear_id = current_id + 2
                current_id += 2
                
                # Append perfectly formatted rows to CSV
                new_rows = pd.DataFrame([
                    {'id': cloudy_id, 'tile_id': location_id, 'date': c_date_str, 'filename': cloudy_rgb_name, 'path': f"train/cloudy/{cloudy_rgb_name}", 'source': 'GEE', 'cloud_pct': c_cloud_pct_dynamic, 'cloud_mask_path': f"train/cloudy/{cloudy_mask_name}", 'paired_id': clear_id, 'notes': 'Cloudy input'},
                    {'id': clear_id, 'tile_id': location_id, 'date': cl_date_str, 'filename': clear_rgb_name, 'path': f"train/clear/{clear_rgb_name}", 'source': 'GEE', 'cloud_pct': cl_cloud_pct_dynamic, 'cloud_mask_path': 'none', 'paired_id': 'null', 'notes': 'Clear ground truth'}
                ])
                df = pd.concat([df, new_rows], ignore_index=True)
                df.to_csv(csv_path, index=False)
                
                pairs_found += 1
                print(f"  > Successfully downloaded and logged pair for {location_id}.")
            else:
                print(f"  > Skipping logging for {location_id} due to download error.")
            
            # Stop after 5 valid pairs per location
            if pairs_found >= 5:
                print(f"\nReached limit (5 pairs) for {location_id}. Skipping remaining pairs.")
                break
                
    print(f"\nCompleted {location_id}. Added {pairs_found} new pairs to metadata.csv.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Automated download of Sentinel-2 Cloud/Clear pairs.')
    parser.add_argument('--lat', type=float, required=True, help='Center latitude (decimal degrees)')
    parser.add_argument('--lon', type=float, required=True, help='Center longitude (decimal degrees)')
    parser.add_argument('--loc_id', type=str, required=True, help='Unique Location prefix (e.g., Agri002)')
    parser.add_argument('--gap', type=int, default=30, help='Maximum days apart for a valid pair')
    parser.add_argument('--year', type=str, default="2023", help='Target year for data collection') # <-- ADD THIS LINE
    args = parser.parse_args()
    
    # Ensure year=args.year is passed into main
    main(args.lat, args.lon, args.loc_id, year=args.year, max_days_apart=args.gap) # <-- UPDATE THIS LINE