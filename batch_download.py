import subprocess
import sys
import time

# Stratified Sampling: Diverse India-Only Coordinates
LOCATIONS = [
    # --- URBAN TARGETS (Gap: 30 days) ---
    {"type": "Urban", "lat": 28.6139, "lon": 77.2090, "desc": "New Delhi (Plains & Flat Roofs)"},
    {"type": "Urban", "lat": 26.2389, "lon": 73.0243, "desc": "Jodhpur, Rajasthan (Arid Stone Architecture)"},
    {"type": "Urban", "lat": 31.1048, "lon": 77.1734, "desc": "Shimla, HP (Sloped Roofs & Mountain Terrain)"},
    {"type": "Urban", "lat": 19.0760, "lon": 72.8777, "desc": "Mumbai, Maharashtra (Coastal Cityscape)"},
    
    # --- AGRICULTURAL TARGETS (Gap: 14 days - Strict!) ---
    {"type": "Agri", "lat": 30.9009, "lon": 75.8572, "desc": "Ludhiana, Punjab (Northern Plains Farmland)"},
    {"type": "Agri", "lat": 26.6965, "lon": 92.3590, "desc": "Tezpur, Assam (Northeast Tea & Terraced Farming)"},
    {"type": "Agri", "lat": 16.8524, "lon": 74.5815, "desc": "Sangli, Maharashtra (Deccan Plateau Agriculture)"},
    
    # --- DESERT & ARID TARGETS (Gap: 45 days - Sand changes slowly) ---
    {"type": "Desert", "lat": 26.9157, "lon": 70.9083, "desc": "Jaisalmer, Rajasthan (Deep Desert Dunes)"},
    {"type": "Desert", "lat": 23.8322, "lon": 69.9610, "desc": "Rann of Kutch, Gujarat (Salt Flats & Scrub)"},
    
    # --- COASTAL TARGETS (Gap: 45 days) ---
    {"type": "Coast", "lat": 13.0827, "lon": 80.2707, "desc": "Chennai, Tamil Nadu (Eastern Coast)"},
    {"type": "Coast", "lat": 21.9497, "lon": 89.1833, "desc": "Sundarbans, West Bengal (Mangrove Delta)"},
    
    # --- FOREST TARGETS (Gap: 30 days) ---
    {"type": "Forest", "lat": 10.0892, "lon": 77.0597, "desc": "Western Ghats, Kerala (Dense Tropical Canopy)"},
    {"type": "Forest", "lat": 34.0837, "lon": 74.7973, "desc": "Gulmarg, Kashmir (Alpine/Pine Forests)"}
]

def run_batch():
    TARGET_YEAR = "2025"

    # Keep track of the counts for the naming convention
    counters = {
        "Urban": 1,
        "Agri": 1,
        "Coast": 2, # Starting at 2 assuming you already have Coast001
        "Desert": 1,
        "Forest": 1
    }

    # Define the temporal gap rules for each terrain type
    gap_rules = {
        "Urban": 30,
        "Agri": 14,
        "Coast": 45,
        "Desert": 45, 
        "Forest": 30
    }

    print(f"Starting batch download for {len(LOCATIONS)} locations across India...\n")

    for loc in LOCATIONS:
        loc_type = loc["type"]
        current_count = counters[loc_type]
        formatted_id = f"{loc_type}{current_count:03d}"
        gap = gap_rules[loc_type]
        
        print(f"========== Processing {formatted_id}: {loc['desc']} ==========")
        
        command = [
            sys.executable, "download_and_index.py",
            "--loc_id", formatted_id,
            "--lat", str(loc["lat"]),
            "--lon", str(loc["lon"]),
            "--gap", str(gap),
            "--year", TARGET_YEAR
        ]
        
        try:
            subprocess.run(command, check=True)
            print(f"--- Successfully finished {formatted_id} ---\n")
        except subprocess.CalledProcessError as e:
            print(f"--- Error running {formatted_id}. Skipping to next. ---\n")
            
        counters[loc_type] += 1
        time.sleep(2) # API Rate Limit protection

    print("Batch completely finished! Check your metadata.csv and dataset folders.")

if __name__ == "__main__":
    run_batch()