import os
import cv2
import pandas as pd

def validate_and_format(base_dir, target_size=(256, 256)):
    print(f"\n--- Starting Validation & Formatting for: {base_dir} ---")
    
    corrupted_files = 0
    processed_files = 0
    
    # Traverse all subdirectories (train/val, cloudy/clear, HR/LR)
    for root, dirs, files in os.walk(base_dir):
        for filename in files:
            # We only want to process the raw Sentinel-2 TIFs
            if filename.endswith(".tif"):
                file_path = os.path.join(root, filename)
                
                # 1. Validation: Check if the file is completely empty (0 bytes)
                if os.path.getsize(file_path) == 0:
                    print(f"[X] Deleting empty file: {filename}")
                    os.remove(file_path)
                    corrupted_files += 1
                    continue
                    
                # 2. Validation: Check if OpenCV can actually read the array
                # IMREAD_UNCHANGED ensures we don't accidentally alter the color channels
                img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    print(f"[X] Deleting corrupted file (Unreadable): {filename}")
                    os.remove(file_path)
                    corrupted_files += 1
                    continue
                    
                # 3. Transformation: Resize to 256x256 using INTER_AREA (Best for downscaling)
                img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
                
                # 4. Formatting: Create new PNG path
                png_filename = filename.replace(".tif", ".png")
                png_path = os.path.join(root, png_filename)
                
                # Save as lightweight PNG and delete the heavy TIF
                cv2.imwrite(png_path, img_resized)
                os.remove(file_path)
                processed_files += 1

    print(f"-> Processed {processed_files} images into 256x256 PNGs.")
    if corrupted_files > 0:
        print(f"-> Purged {corrupted_files} corrupted files.")
    else:
        print("-> No corrupted files found!")

def update_metadata(csv_path):
    if not os.path.exists(csv_path):
        return
        
    print(f"\n--- Updating Metadata Ledger: {csv_path} ---")
    df = pd.read_csv(csv_path)
    
    # Replace all .tif extensions with .png in the CSV string columns
    for col in ['filename', 'path', 'cloud_mask_path']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(".tif", ".png")
            
    # Purge any rows where the file was deleted due to corruption
    base_dir = os.path.dirname(csv_path)
    valid_rows = []
    
    for index, row in df.iterrows():
        full_path = os.path.join(base_dir, str(row['path']))
        # Keep the row only if the new .png file actually exists on the hard drive
        valid_rows.append(os.path.exists(full_path))
            
    df = df[valid_rows]
    df.to_csv(csv_path, index=False)
    print("-> Metadata successfully synced with the new PNG file paths.\n")

if __name__ == "__main__":
    print("==================================================")
    print("  PHASE 2 FINAL PURGE: Validation & Standardization ")
    print("==================================================")
    
    cr_dir = os.path.join("dataset", "cloud_removal")
    sr_dir = os.path.join("dataset", "super_resolution")
    cr_csv = os.path.join(cr_dir, "metadata.csv")
    
    # 1. Process Cloud Removal Dataset & Sync its CSV
    if os.path.exists(cr_dir):
        validate_and_format(cr_dir)
        update_metadata(cr_csv)
        
    # 2. Process Super-Resolution Dataset (No CSV to sync here)
    if os.path.exists(sr_dir):
        validate_and_format(sr_dir)
        
    print("==================================================")
    print(" PIPELINE COMPLETE! Datasets are 100% PyTorch-ready.")
    print("==================================================")