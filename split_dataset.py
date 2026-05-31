import os
import pandas as pd
import shutil
import random

def split_train_val(val_split_ratio=0.15):
    # Set directories
    base_dir = os.path.join("dataset", "cloud_removal")
    csv_path = os.path.join(base_dir, "metadata.csv")
    
    print("--- Starting Train/Val Dataset Split ---")
    
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {csv_path}")
        return

    # Read the metadata
    df = pd.read_csv(csv_path)
    
    # Identify all cloudy images
    cloudy_df = df[df['notes'] == 'Cloudy input']
    
    # Group by the clear image ID (paired_id) to keep pairs together
    unique_clear_ids = cloudy_df['paired_id'].dropna().unique()
    
    # Calculate how many clear images (and their cloudy pairs) to move
    val_size = int(len(unique_clear_ids) * val_split_ratio)
    if val_size == 0: val_size = 1
    
    # Randomly select the clear IDs for the validation set (Seed 42 for consistency)
    random.seed(42)
    val_clear_ids = random.sample(list(unique_clear_ids), val_size)
    
    print(f"Found {len(unique_clear_ids)} unique ground-truth clear images.")
    print(f"Moving {val_size} clear images and all their associated cloudy images to the validation set...")
    
    items_moved = 0
    
    for clear_id in val_clear_ids:
        # 1. Process the Clear Image
        clear_row_idx = df.index[df['id'] == clear_id].tolist()
        if not clear_row_idx:
            continue
        clear_row_idx = clear_row_idx[0]
        
        old_clear_path = os.path.join(base_dir, str(df.at[clear_row_idx, 'path']))
        new_clear_rel_path = f"val/clear/{str(df.at[clear_row_idx, 'filename'])}"
        new_clear_path = os.path.join(base_dir, new_clear_rel_path)
        
        # Move clear file
        if os.path.exists(old_clear_path):
            shutil.move(old_clear_path, new_clear_path)
            items_moved += 1
        df.at[clear_row_idx, 'path'] = new_clear_rel_path
        
        # 2. Process ALL associated Cloudy Images & Masks
        associated_cloudy_idx = df.index[(df['notes'] == 'Cloudy input') & (df['paired_id'] == clear_id)].tolist()
        
        for c_idx in associated_cloudy_idx:
            # Move Cloudy RGB
            old_cloudy_path = os.path.join(base_dir, str(df.at[c_idx, 'path']))
            new_cloudy_rel_path = f"val/cloudy/{str(df.at[c_idx, 'filename'])}"
            new_cloudy_path = os.path.join(base_dir, new_cloudy_rel_path)
            
            if os.path.exists(old_cloudy_path):
                shutil.move(old_cloudy_path, new_cloudy_path)
                items_moved += 1
            df.at[c_idx, 'path'] = new_cloudy_rel_path
            
            # Move Cloudy Mask (QA60)
            old_mask_path = os.path.join(base_dir, str(df.at[c_idx, 'cloud_mask_path']))
            mask_filename = os.path.basename(old_mask_path)
            new_mask_rel_path = f"val/cloudy/{mask_filename}"
            new_mask_path = os.path.join(base_dir, new_mask_rel_path)
            
            if os.path.exists(old_mask_path):
                shutil.move(old_mask_path, new_mask_path)
                items_moved += 1
            df.at[c_idx, 'cloud_mask_path'] = new_mask_rel_path

    # Save the updated paths back to the CSV
    df.to_csv(csv_path, index=False)
    
    print(f"\n--- Split Complete! ---")
    print(f"Successfully moved {items_moved} total files into the 'val' folders.")
    print("Your metadata.csv has been fully updated with the new file paths.")

if __name__ == "__main__":
    split_train_val()