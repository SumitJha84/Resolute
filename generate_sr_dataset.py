import os
import cv2
import shutil

def create_sr_dataset(scale_factor=4):
    print("--- Starting Super-Resolution Dataset Generation ---")
    print("Status: Preserving strict Train/Val splits. No CSV generation.")
    
    # Define paths
    base_cr_dir = os.path.join("dataset", "cloud_removal")
    base_sr_dir = os.path.join("dataset", "super_resolution")
    
    # We only want to use the CLEAR images as our ground truth, preserving existing splits
    splits = ["train", "val"]
    
    files_processed = 0

    for split in splits:
        cr_clear_dir = os.path.join(base_cr_dir, split, "clear")
        
        # Check if the split directory exists
        if not os.path.exists(cr_clear_dir):
            print(f"Skipping {split} - folder not found.")
            continue
            
        # Setup the new SR directories
        sr_hr_dir = os.path.join(base_sr_dir, split, "HR")
        sr_lr_dir = os.path.join(base_sr_dir, split, "LR")
        
        os.makedirs(sr_hr_dir, exist_ok=True)
        os.makedirs(sr_lr_dir, exist_ok=True)
        
        # Process every clear image in the folder
        for filename in os.listdir(cr_clear_dir):
            if not filename.endswith(".tif"):
                continue
                
            original_path = os.path.join(cr_clear_dir, filename)
            hr_path = os.path.join(sr_hr_dir, filename)
            lr_path = os.path.join(sr_lr_dir, filename)
            
            # 1. Create the HR Image (Exact copy of the clear image)
            shutil.copy2(original_path, hr_path)
            
            # 2. Create the LR Image (The artificially degraded version)
            # Read the image using OpenCV
            img = cv2.imread(original_path, cv2.IMREAD_UNCHANGED)
            
            if img is None:
                print(f"Error reading {filename}. Skipping.")
                continue
                
            # Get original dimensions
            height, width = img.shape[:2]
            
            # Calculate the new, smaller dimensions
            new_width = width // scale_factor
            new_height = height // scale_factor
            
            # Shrink the image (Degradation using Bicubic Interpolation)
            img_shrunk = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            
            # Save the Low-Resolution version
            cv2.imwrite(lr_path, img_shrunk)
            
            files_processed += 1
            
    print(f"\n--- Generation Complete! ---")
    print(f"Successfully created {files_processed} perfectly matched LR/HR pairs.")
    print(f"Your Super-Resolution dataset is fully prepared for a {scale_factor}x upscale model.")

if __name__ == "__main__":
    create_sr_dataset(scale_factor=4)