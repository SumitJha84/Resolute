# Resolute

An end-to-end satellite image processing pipeline for **Cloud Removal** (Pix2Pix) and **Super-Resolution Enhancement** (SRGAN/ESRGAN) on Sentinel-2 imagery, trained on a highly curated dataset of India's diverse geographical zones.

---

## 🚀 Quick Start — Running the Project

> Start all three services in **separate terminals** in this exact order. The ML service must be fully loaded before starting the backend.

### ⚠️ Prerequisites — Download Model Checkpoints First

The trained GAN weights are **not in the repo** (6.44 GB). Download them before starting any service:

📥 **[Download Model Checkpoints (Google Drive)](https://drive.google.com/drive/folders/1cOd8n6HV4sUq4JxiqjYMS-r7167sIcrI?usp=sharing)**

Place the downloaded folder at `c:\Resolute\models_checkpoints\` so it contains:
```
models_checkpoints/
├── cloud_removal/
│   ├── best_psnr.pth
│   └── latest.pth
└── super_resolution/
    ├── best_psnr.pth
    └── latest.pth
```

### Terminal 1 — 🐍 ML Service (FastAPI + GAN Models)

```powershell
cd ml-service
.venv\Scripts\activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Wait until you see **`Pipeline ready on device: cuda`** (or `cpu`) in the logs before proceeding.

### Terminal 2 — 🟢 Node.js Backend

```powershell
cd backend-node
npm run dev
```

### Terminal 3 — ⚛️ React Frontend

```powershell
cd frontend
npm run dev
```

Open **`http://localhost:5173`** in your browser to use the application.

### Service URLs

| Service | URL |
|---------|-----|
| 🐍 ML Service (FastAPI) | `http://localhost:8000` |
| 🟢 Node.js Backend | `http://localhost:3000` |
| ⚛️ React Frontend | `http://localhost:5173` |

### Health Checks

```powershell
# ML service — should return {"status": "ok", "pipeline_loaded": true}
curl http://localhost:8000/health

# Node backend — should return uptime and ML service URL
curl http://localhost:3000/health
```

> **First time setup?** See [Section 10: Getting Started (Local)](#10-getting-started-local) for prerequisites, venv setup, and dataset generation before running the above commands.

---

## Phase 2, Part 1: Dataset Engineering & Pipeline Architecture

This repository contains the automated data engineering pipeline for a two-stage Generative Adversarial Network (GAN) system. The project performs **Cloud Removal (Stage 1)** followed by **Super-Resolution Enhancement (Stage 2)** on Sentinel-2 satellite imagery.

To accommodate hardware constraints (training locally on a **4GB GPU**) while maintaining high model intelligence, we built a highly curated, custom dataset focused exclusively on the diverse geographical zones of India.

---

## Project Structure

```
Resolute/
├── backend-node/                   # Node.js backend API server
│   ├── controllers/
│   │   └── imageController.js      # Handles image upload & output retrieval
│   ├── routes/
│   │   └── imageRoutes.js          # Express routes with multer config
│   ├── services/
│   │   └── mlService.js            # Communicates with ML microservice
│   ├── middlewares/
│   │   └── uploadValidator.js      # Validates file type & size
│   ├── uploads/                    # Uploaded images (multer storage)
│   ├── outputs/                    # Processed results
│   ├── app.js                      # Express entry point
│   └── package.json
├── ml-service/                     # Python ML microservice (FastAPI)
│   ├── main.py                     # FastAPI app (Serving layer)
│   ├── requirements.txt            # Python dependencies
│   │
│   ├── configs/                    # YAML training hyperparameter configs
│   │   ├── cloudremoval.yaml       # Pix2Pix training config
│   │   └── sr.yaml                 # SRGAN training config
│   │
│   ├── data_loaders/               # PyTorch Dataset & DataLoader classes
│   │   ├── cloud_dataset.py        # Parses metadata CSV to yield image pairs
│   │   └── sr_dataset.py           # HR/LR filename-based pair loader
│   │
│   ├── models/                     # PyTorch model architectures
│   │   ├── cloud_removal.py        # UNet Generator & PatchGAN Discriminator
│   │   └── super_resolution.py     # SRResNet & SRGAN Discriminator
│   │
│   ├── training/                   # Training loop scripts
│   │   ├── train_cloudremoval.py   # Pix2Pix training loop
│   │   ├── train_sr.py             # SRGAN training loop (pretrain + finetune)
│   │   └── utils.py                # Loss functions, PSNR/SSIM metrics
│   │
│   ├── inference/                  # Inference scripts for trained models
│   │   └── pipeline.py             # Wrapper used by FastAPI main.py
│   │
│   └── preprocessing/              # Input preparation for inference
│       └── preprocess.py           # Preprocessing user uploads
│
├── frontend/                       # React + Vite + Tailwind frontend
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   │   ├── UploadArea.jsx      # Drag-and-drop file upload
│   │   │   ├── ProgressBar.jsx     # Upload & processing progress
│   │   │   ├── ResultViewer.jsx    # Enhanced image display
│   │   │   ├── CompareSlider.jsx   # Before/after image comparison
│   │   │   └── JobList.jsx         # Recent enhancement history
│   │   ├── pages/
│   │   │   ├── Home.jsx            # Landing page with upload area
│   │   │   ├── Processing.jsx      # Processing status & spinner
│   │   │   └── Results.jsx         # Results with compare slider
│   │   ├── services/
│   │   │   └── api.js              # Axios wrappers for backend API
│   │   ├── hooks/
│   │   ├── utils/
│   │   ├── App.jsx                 # Root layout, navbar & routes
│   │   ├── index.jsx               # ReactDOM entry + BrowserRouter
│   │   └── index.css               # Tailwind directives & utilities
│   ├── index.html                  # Vite entry HTML
│   ├── package.json
│   ├── vite.config.js              # Vite config with /api proxy
│   ├── tailwind.config.js          # Tailwind content paths & theme
│   └── postcss.config.js
├── dataset/
│   ├── cloud_removal/              # Cloud removal training data
│   │   ├── train/
│   │   │   ├── cloudy/             # Cloudy RGB + QA60 mask inputs
│   │   │   └── clear/              # Clear RGB ground truth
│   │   ├── val/
│   │   │   ├── cloudy/
│   │   │   └── clear/
│   │   └── metadata.csv            # Full relational index of all pairs
│   └── super_resolution/           # Super-resolution training data
│       ├── train/
│       │   ├── hr/                 # High-resolution ground truth (10m)
│       │   └── lr/                 # Low-resolution input (4× downscaled)
│       ├── val/
│       │   ├── hr/
│       │   └── lr/
│       └── metadata.csv
├── models_checkpoints/             # Saved model weights & checkpoints (6.44 GB — not in git)
│                                   # 📥 Download: https://drive.google.com/drive/folders/1cOd8n6HV4sUq4JxiqjYMS-r7167sIcrI?usp=sharing
├── outputs/                        # Generated outputs and results
│
│── download_and_index.py           # Core: Downloads Sentinel-2 pairs from GEE
│── batch_download.py               # Batch: Multi-location download (single year)
│── year_wise_batch_download.py     # Batch: Multi-location download (multi-year)
│── split_dataset.py                # Splits cloud_removal data into train/val
│── generate_sr_dataset.py          # Generates super-resolution LR/HR pairs
└── README.md
```

---

## 1. The Cloud Removal Dataset (Pix2Pix)

Instead of relying on generic, massive global datasets, we built a targeted scraping pipeline using the **Google Earth Engine (GEE) API** to fetch temporally paired Sentinel-2 images.

### Collection Parameters

| Parameter             | Value                                     |
|-----------------------|-------------------------------------------|
| **Satellite**         | Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED`)|
| **Patch Size**        | 3km × 3km (1500m buffer from center)      |
| **Resolution**        | 10 meters per pixel                        |
| **Bands Extracted**   | B4 (Red), B3 (Green), B2 (Blue), QA60 (Cloud Mask) |
| **Cloudy Target**     | 20% – 70% cloud cover                     |
| **Clear Target (GT)** | < 5% cloud cover                           |
| **Temporal Gap**      | 14 – 45 days (terrain-dependent)           |
| **Pairs per Location**| 5 per year (optimization limit)            |

### Stratified Sampling (The India Scope)

To ensure the GAN learns **structural rules** rather than memorizing color, coordinates were carefully selected across 5 distinct Indian biomes:

| Biome | Locations | Temporal Gap | Visual Characteristics |
|-------|-----------|-------------|----------------------|
| **Urban** | Delhi, Jodhpur, Shimla, Mumbai | 30 days | Flat concrete roofs, dense grids, varied architecture |
| **Agriculture** | Ludhiana, Tezpur, Sangli | 14 days | Shifting seasonal colors, crop lines, terraced farming |
| **Desert** | Jaisalmer, Rann of Kutch | 45 days | Arid stone, highly reflective sand, slow-changing terrain |
| **Forest/Mountain** | Western Ghats, Gulmarg | 30 days | Sloped roofs, alpine trees, dense tropical canopy |
| **Coast/Delta** | Chennai, Sundarbans | 45 days | Water-to-land boundaries, mangrove deltas |

### Train / Validation Split

- **Total dataset size:** ~400–430 pairs across 13 locations × 4 years (2022–2025)
- **Split ratio:** Strict **15% validation split** (`random.seed(42)` for reproducibility)
- **Relational Splitting:** The split was executed based on the unique ID of the *clear* ground truth image. If a clear image was moved to `val/`, **all associated cloudy images from different dates were also moved**. This prevents the DataLoader from breaking and ensures the model is evaluated on strictly unseen geographical coordinates.

---

## 2. The Super-Resolution Dataset (SRGAN / ESRGAN)

To train the Super-Resolution model, we utilized **Self-Supervised Degradation** on the `clear` images obtained from the Cloud Removal pipeline.

| Component | Description |
|-----------|-------------|
| **HR Ground Truth** | The original 10m Sentinel-2 clear images (direct copies) |
| **LR Inputs** | Generated by degrading HR images using **Bicubic Interpolation** (`INTER_CUBIC`) at **4× scale factor** (simulating 40m resolution) |
| **Pairing** | Strict 1:1 identical filenames between `hr/` and `lr/` directories |

### Preventing Data Leakage

The Train/Val split boundaries established in the Cloud Removal dataset were **strictly preserved** in the Super-Resolution dataset. We intentionally avoided re-pooling and scrambling the SR dataset.

> **Reasoning:** In a sequential pipeline, if the Cloud Removal model trained on an image of Delhi, but that same image was used as the validation test for Super-Resolution, the end-to-end evaluation metrics would be artificially inflated and scientifically invalid. The preserved splits act as a strict **"Quarantine Zone."**

---

## 3. Key Engineering Decisions & Trade-offs

### Q: Why restrict the dataset to India instead of global coordinates?

**Scope and hardware optimization.** Training a generalized global model requires massive batch sizes and VRAM. By restricting to India and using stratified sampling across 5 biomes, we expose the GAN to extreme variances (deserts vs. mountains vs. coastlines) using only ~430 pairs — a dataset size that a local **16GB RAM / 4GB GPU** system can actually train efficiently without sacrificing structural diversity.

### Q: Why pull data from historical years like 2022, 2023, and 2024?

**Temporal Augmentation.** Using complete calendar years guarantees the model sees full seasonal cycles (including the Indian monsoon). By iterating the download scripts across multiple years for the same coordinates, we multiply the dataset size and force the GAN to learn **permanent physical structures** (buildings, rivers, mountains) rather than overfitting to specific seasonal lighting or vegetation states.

### Q: Why doesn't the Super-Resolution dataset use a CSV?

**Native PyTorch DataLoader mapping.** It relies on strict 1:1 identical filenames between the `hr/` and `lr/` directories. This allows the PyTorch `ImageFolder`-style DataLoader to automatically map inputs to ground truths natively, without requiring a middleman CSV tracker. This is a standard practice in super-resolution research (used by EDSR, RCAN, Real-ESRGAN).

### Q: Why limit to 5 pairs per location per year?

**API rate limiting and diminishing returns.** GEE has usage quotas, and satellite revisit patterns mean that beyond ~5 pairs, you start getting near-duplicate orbital passes of the same tile. 5 unique temporal windows per location gives seasonal diversity without redundancy.

### Q: Why use a 3km × 3km patch size?

**Memory-friendly training tiles.** At 10m resolution, a 3km patch produces a ~300×300 pixel image — large enough for meaningful spatial context but small enough that a batch of 8–16 fits comfortably in 4GB of VRAM during Pix2Pix training.

### Q: Why is the temporal gap terrain-dependent (14 vs. 45 days)?

**Ground truth validity.** Agricultural land changes rapidly (crop cycles, harvest), so a 14-day gap ensures the *clear* image is still a valid ground truth for the *cloudy* input. Desert terrain changes extremely slowly, so a 45-day gap is acceptable and helps find more valid pairs in regions with sparse clear-sky windows.

---

## 4. Pipeline Scripts

### `download_and_index.py` — Core GEE Downloader

The core API integration. Connects to Sentinel-2, finds temporally close clear/cloudy pairs within the specified gap, downloads RGB TIFs and QA60 cloud masks, and logs all metadata to CSV with relational pair IDs.

```bash
python download_and_index.py --lat 18.92 --lon 72.82 --loc_id Coast001 --gap 45 --year 2023
```

| Argument    | Description                              | Default  |
|-------------|------------------------------------------|----------|
| `--lat`     | Center latitude (decimal degrees)        | Required |
| `--lon`     | Center longitude (decimal degrees)       | Required |
| `--loc_id`  | Unique location prefix (e.g., `Urban003`)| Required |
| `--gap`     | Max days apart for a valid pair          | `30`     |
| `--year`    | Target year for data collection          | `2023`   |

### `batch_download.py` — Multi-Location Orchestrator (Single Year)

Loops through all 13 stratified coordinates and dynamically injects terrain-specific gap rules. Uses `sys.executable` to ensure the virtual environment is inherited by subprocesses.

```bash
python batch_download.py
```
- Edit `TARGET_YEAR` inside the script (default: `2025`)
- Includes 2-second API rate limit protection between locations

### `year_wise_batch_download.py` — Multi-Year Orchestrator

Same as `batch_download.py` but iterates across multiple years to build the full temporal augmentation dataset autonomously.

```bash
python year_wise_batch_download.py
```
- Edit `TARGET_YEARS` list inside the script (default: `["2022", "2023", "2024", "2025"]`)

### `split_dataset.py` — Relational Train/Val Splitter

Parses `metadata.csv` to group image families by their ground-truth clear image ID, then enforces the 15% validation split without breaking pair relationships. All file paths in the CSV are updated in-place.

```bash
python split_dataset.py
```

### `generate_sr_dataset.py` — Super-Resolution Pair Generator

Duplicates clear images as HR ground truths and applies 4× bicubic degradation to generate LR inputs. Strictly respects the validation quarantine established by `split_dataset.py`.

```bash
python generate_sr_dataset.py
```

---

## 5. ML Service Architecture

The `ml-service/` directory follows a **hybrid architecture** — combining a config-driven training pipeline with a FastAPI serving layer for inference.

### Directory Responsibilities

| Directory | Purpose |
|-----------|---------|
| `configs/` | YAML hyperparameter files — all training settings (learning rate, batch size, epochs, loss weights) are externalized here for reproducibility |
| `data_loaders/` | PyTorch `Dataset` and `DataLoader` classes that parse the Phase 2 dataset structures |
| `models/` | Pure PyTorch `nn.Module` architecture definitions (no training logic) |
| `training/` | Training loop scripts and shared utilities (losses, metrics, checkpointing) |
| `inference/` | Post-training inference pipeline consumed by `main.py` |
| `preprocessing/` | Input sanitization and preparation for user-uploaded images |

### Training Workflow

#### Stage 1: Cloud Removal (Pix2Pix)
```bash
cd ml-service
python -m training.train_cloudremoval --config configs/cloudremoval.yaml
```

#### Stage 2: Super-Resolution (SRGAN)
```bash
# Phase 1: SRResNet pre-training (pixel-wise MSE)
python -m training.train_sr --config configs/sr.yaml --phase pretrain

# Phase 2: SRGAN adversarial fine-tuning
python -m training.train_sr --config configs/sr.yaml --phase finetune --resume ../../models_checkpoints/super_resolution/srresnet_epoch100.pth
```

### Config-Driven Design

All training hyperparameters are stored in `configs/*.yaml` rather than hardcoded:
- **Model architecture** — channel counts, number of residual blocks, upscale factor
- **Data paths** — relative paths to dataset directories and metadata CSVs
- **Training schedule** — epochs, batch size, learning rates, loss weights, scheduler params
- **Checkpointing** — save frequency, directory, retention count

This ensures every training run is fully reproducible and auditable.

---

## Phase 3: ML Models Implementation & Baseline Training

With the datasets curated and quarantined into train/validation splits, Phase 3 covers the neural network architectures, PyTorch data loaders, and training loop implementation — engineered to run efficiently on a **4GB VRAM GPU**.

---

### Model Architectures

#### Stage 1: Cloud Removal (Conditional GAN / Pix2Pix)

| Component | Details |
|-----------|---------|
| **Generator** | U-Net encoder-decoder with skip connections to preserve spatial hierarchies from the cloudy input |
| **Discriminator** | 70×70 PatchGAN — evaluates structure at the scale of local patches for realistic local textures |
| **Loss Function** | Hybrid of Adversarial Loss (BCE) + L1 Reconstruction Loss for pixel-wise similarity to ground truth |

#### Stage 2: Super-Resolution (SRGAN / SRResNet)

| Component | Details |
|-----------|---------|
| **Generator** | Deep Residual blocks + PixelShuffle upsampling layers (4× scale factor) |
| **Training Strategy** | First trained as **SRResNet** (Content Loss only) to establish a PSNR/SSIM baseline; then fine-tuned with Adversarial + VGG-based Perceptual losses for full SRGAN |

---

### Key Engineering Decisions & Trade-offs

#### Q: Why merge training scripts and inference API into a single `ml-service`?

**Shared Blueprint Architecture.** `main.py` (FastAPI serving layer) and the `training/` scripts both import from the same `models/` Python files. If the U-Net architecture is updated during research, the production API inherits the exact same tensor logic automatically — preventing version mismatch.

#### Q: How does the pipeline survive mid-training system crashes?

**Stateful Checkpoint Recovery.** The `save_checkpoint` utility writes a dictionary containing: `model_state`, `optim_state` (momentum/LR), current `epoch`, and `val_psnr`. A `--resume` CLI flag detects `latest.pth` and hot-loads all weights and optimizer momentum back into the GPU, preventing the loss of days of compute.

#### Q: How are 4GB GPU memory constraints handled during validation?

**OOM-Safe Visual Grids.** Generating side-by-side validation image grids (Input vs. Prediction vs. Ground Truth) for TensorBoard can trigger Out-Of-Memory crashes. The `make_comparison_grid` functions are wrapped in `try/except` blocks that catch `RuntimeError`, execute `torch.cuda.empty_cache()`, and safely skip visual logging for that epoch without killing the main training loop.

#### Q: Why use decoupled YAML configuration files?

**Experiment Reproducibility.** `configs/cloudremoval.yaml` and `configs/sr.yaml` externalize all hyperparameters (learning rates, loss weights, batch sizes, dataset paths). These files are version-controlled, ensuring every checkpoint can be mathematically reproduced.

---

### Phase 3 Pipeline Scripts

| Script / Directory | Description |
|--------------------|-------------|
| `configs/*.yaml` | Centralized hyperparameter routing for batch sizes, learning rates, and dataset paths |
| `data_loaders/cloud_dataset.py` | Custom PyTorch `Dataset` — parses Phase 2 CSVs to yield cloudy/clear image pairs |
| `data_loaders/sr_dataset.py` | Custom PyTorch `Dataset` — maps 1:1 identical HR/LR filenames natively |
| `models/` | Raw PyTorch `nn.Module` classes (`Generator` and `Discriminator` definitions) |
| `training/train_cloudremoval.py` | Pix2Pix training engine — tracks PSNR/SSIM/LPIPS, logs to TensorBoard/wandb, saves `best_psnr.pth` |
| `training/train_sr.py` | SR training engine — toggle between `baseline` (content-loss) and `gan` (adversarial + perceptual) modes |

---

### Getting Started (Training Locally)

**1. Sanity Check — Validate DataLoaders & Tensor Shapes**
```bash
python ml-service/training/train_cloudremoval.py \
  --config ml-service/configs/cloudremoval.yaml \
  --debug --max_samples 200
```

> **⚠️ Training from Scratch — Delete Checkpoints First**
>
> The training scripts have **auto-resume** built in — if any `.pth` files exist in `models_checkpoints/`, the script will automatically load them and **continue from where it left off**, not start fresh.
>
> To train completely from scratch, delete both checkpoint folders first:
> ```powershell
> # Windows
> Remove-Item -Recurse -Force models_checkpoints\cloud_removal\*
> Remove-Item -Recurse -Force models_checkpoints\super_resolution\*
> ```
> ```bash
> # macOS / Linux
> rm -rf models_checkpoints/cloud_removal/*
> rm -rf models_checkpoints/super_resolution/*
> ```
> This also prevents **weight contamination** — if you changed the dataset or architecture, old weights from a different training run will corrupt the new one.

**2. Full Training Run**
```bash
python ml-service/training/train_cloudremoval.py --config ml-service/configs/cloudremoval.yaml
python ml-service/training/train_sr.py --config ml-service/configs/sr.yaml
```

**3. Resume Training from a Crash / Pause**
```bash
python ml-service/training/train_cloudremoval.py \
  --config ml-service/configs/cloudremoval.yaml \
  --resume ml-service/models_checkpoints/cloud_removal/latest.pth
```

---

## Phase 4: Dataset Debugging, Multi-Year Generation & Model Training Setup

### Overview
This phase focused on debugging the automated dataset generation pipeline, standardizing the PyTorch-ready image datasets, and initializing the training loop for the GAN-Based Satellite Image Enhancement System. 

To accommodate hardware constraints (training locally on a 4GB VRAM GPU), batch sizes were reduced, and a robust auto-resume checkpointing system was implemented to prevent data loss during long training runs.

---

### Key Milestones Achieved

1. **Fixed the "Pitch-Black" Image Bug:** Refactored the Google Earth Engine (GEE) download script to apply server-side contrast stretching.
2. **Temporal Augmentation:** Transitioned from a single-year download to a multi-year batch architecture (2022-2025) to prevent the GAN from overfitting to seasonal colors and to 4x the dataset size.
3. **Pipeline Ordering Standardized:** Established the strict execution order for Super-Resolution dataset generation to prevent catastrophic upscaling.
4. **Training Loop Bulletproofed:** Audited the Pix2Pix training script, confirmed the `auto-resume` logic, and added the critical `latest.pth` save trigger to ensure seamless crash recovery.

---

### Technical Q&A & Pipeline Logic

During this phase, several critical architectural questions were addressed to ensure the integrity of the machine learning data:

#### Q: Why did the downloaded satellite images turn completely black?
**A:** Raw Sentinel-2 data measures surface reflectance on a scale of `0` to roughly `10,000`. Standard land features naturally sit very low on this scale (e.g., `500-1500`). When OpenCV converted these raw arrays directly to 8-bit PNGs (`0-255`), the values were crushed mathematically, resulting in near-zero (black) pixels. 
* **The Fix:** We updated `download_and_index.py` to use `ee.Image.visualize(min=0, max=3000)`. This forces Google's servers to cap the reflectance at 30% and perform a perfect linear contrast stretch *before* downloading the image as an 8-bit array.

#### Q: Did I need to re-download the data, or could I just fix the formatting script?
**A:** A complete re-download was required. The original pipeline was designed to delete the heavy `.tif` files immediately after creating the `.png` files to save disk space. Because the raw data was deleted, it could not be retroactively stretched.

#### Q: Why is `year_wise_batch_download.py` better than standard `batch_download.py`?
**A:** Deep learning models require temporal diversity. By looping through multiple years for the exact same geographical coordinates, the GAN learns the *permanent* physical structures of the landscape rather than memorizing temporary seasonal lighting, shadows, or crop states. It also safely bypasses the 5-pair-per-location orbital limit, yielding over 250 highly diverse image pairs.

#### Q: What caused the `pandas.errors.EmptyDataError` during the batch download?
**A:** When manually purging the corrupted dataset folders, an empty `metadata.csv` (0 bytes) was left behind. The script attempted to read this file to append new rows, but crashed because there were no columns to parse. Deleting the file allowed the script to automatically generate a fresh, properly formatted CSV.

#### Q: What is the correct execution order for the Super-Resolution (SR) dataset?
**A:** Execution order is critical to prevent mathematical contamination:
1. **Run `format_dataset.py` FIRST:** This resizes the newly downloaded true-color `.tif` files into `256x256` `.png` files.
2. **Run `create_sr_dataset.py` SECOND:** This reads the `256x256` images, copies them as High-Resolution (HR) ground truths, and shrinks them down by 4x to create `64x64` Low-Resolution (LR) inputs.
* *Warning:* Running these out of order causes the formatting script to blindly upscale the `64x64` images back to `256x256`, which destroys the degradation data and leads to CUDA OutOfMemory errors during SRResNet training.

#### Q: What happens if the training script is interrupted?
**A:** The `train_cloudremoval.py` script has an auto-resume feature. If no `--resume` flag is provided, it automatically searches the checkpoint directory for `latest.pth`. If found, it loads the model weights, optimizer states, and the exact epoch number, and continues the learning rate scheduler seamlessly.
* *Note:* Before starting the fresh dataset training, all old checkpoints from the corrupted "black image" dataset were purged to prevent weight contamination and catastrophic forgetting.

---

## 7. Dataset Statistics

| Metric | Cloud Removal | Super-Resolution |
|--------|--------------|-----------------|
| **Total Pairs** | ~400–430 | Derived from CR clear images |
| **Train Split** | ~85% (~344 rows) | Mirrors CR boundaries |
| **Val Split** | ~15% (~60 rows) | Mirrors CR boundaries |
| **Locations** | 13 across India | Same |
| **Years Covered** | 2022, 2023, 2024, 2025 | Same |
| **Terrain Types** | Urban, Agri, Desert, Forest, Coast | Same |

---

## Phase 5 — Frontend (React) & Backend Integration

### Overview

Phase 5 delivers the user-facing React application and wires it end-to-end with the Node.js backend and Python ML service. Users can upload cloudy or low-resolution satellite images through a polished drag-and-drop interface, watch real-time progress as the GAN pipeline processes the image, and compare original vs. enhanced results with an interactive slider.

---

### Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Bundler** | Vite 6 | Sub-second HMR, dev proxy to Node backend |
| **UI** | React 18 | Component-based SPA |
| **Styling** | Tailwind CSS 3 | Utility-first responsive design, custom `brand` palette |
| **Routing** | react-router-dom v6 | Client-side navigation with state passing |
| **HTTP** | Axios | Upload progress callbacks, abort controller support |
| **Upload** | react-dropzone | Drag-and-drop with MIME/size validation |
| **Comparison** | react-compare-slider | Before/after interactive swipe slider |
| **Notifications** | react-hot-toast | Success/error toast messages |

---

### Architecture & User Flow

```
Home ──[File + previewUrl]──▶ Processing ──[originalUrl + enhancedUrl]──▶ Results
   (react-router state)          (react-router state)
```

1. **Home** — User drags a satellite image onto the `UploadArea`. Client-side validation (PNG/JPEG/TIFF, max 50 MB) fires immediately; rejected files trigger a toast explaining the reason. Valid files show a thumbnail preview. Clicking **Enhance Image** navigates to `/processing` with the `File` object passed via router state.

2. **Processing** — On mount, calls `uploadForEnhancement()` from `api.js`. Axios's `onUploadProgress` drives the progress bar from 0–40% (upload phase). Once bytes are sent, the backend blocks while the GAN pipeline runs; a simulated animation fills the bar from 40–100% (processing phase). On success, auto-navigates to `/results`; on failure, shows an error card with troubleshooting hints and a "Try Again" button.

3. **Results** — Reads `originalUrl` and `enhancedUrl` from router state. Renders the `ResultViewer` with two view modes (interactive slider and side-by-side grid). A blob-based download handler saves the enhanced image locally. Clicking "Upload Another Image" returns to Home.

All three pages guard against missing router state — direct navigation to `/processing` or `/results` redirects to Home with a toast notification.

---

### Core Components

| Component | File | Key Features |
|-----------|------|-------------|
| **UploadArea** | `src/components/UploadArea.jsx` | `react-dropzone` integration, drag-active/reject visual cues, toast errors on rejection, thumbnail preview with clear button, `disabled` prop during processing |
| **ProgressBar** | `src/components/ProgressBar.jsx` | Smooth CSS transitions, pulsing live dot, stage label + percentage, brand-blue → green color shift at 100%, pipeline sub-step markers (Upload → Cloud Removal → Super-Res → Done) |
| **CompareSlider** | `src/components/CompareSlider.jsx` | `react-compare-slider` with glassmorphism handle, `object-fit: contain` for large satellite images, labeled footer with colored dots, keyboard arrow support |
| **ResultViewer** | `src/components/ResultViewer.jsx` | Wraps CompareSlider, two view modes (Slider / Side by Side) with toggle, blob-based download with fallback, "Upload Another" reset button |

---

### API Service Layer (`src/services/api.js`)

The service layer was built after auditing the actual Node backend contracts (`imageController.js`, `uploadValidator.js`, `imageRoutes.js`):

| Function | Endpoint | Details |
|----------|----------|---------|
| `uploadForEnhancement(file, onProgress, signal)` | `POST /api/enhance` | `FormData` with `"image"` field, progress callback (0-100%), `AbortSignal` for cancellation |
| `pollResult(jobId, onStatus, signal)` | `GET /api/result/:id` | Pre-built for Phase 6 async migration — polls every 3s, max 100 attempts |
| `healthCheck()` | `GET /health` | Backend liveness probe |

**Error handling** is centralised via an Axios response interceptor that maps HTTP status codes (400, 502, 504, 500) to user-friendly messages through a custom `ApiError` class. Client-side validation rejects null files, wrong MIME types, and oversized files *before* burning upload bandwidth.

---

### Configuration

| File | Purpose |
|------|---------|
| `vite.config.js` | Dev proxy — `/api/*` forwarded to `localhost:3000`, eliminating CORS in development |
| `.env` | `VITE_API_BASE_URL=http://localhost:3000` for production; `VITE_MOCK_API=true/false` toggles offline testing |
| `tailwind.config.js` | Content paths for tree-shaking, custom `brand` blue palette, Inter font family |
| `postcss.config.js` | Wires Tailwind CSS and Autoprefixer into Vite |
| `index.html` | Google Fonts preconnect, SEO meta tags, dark background |

---

### Accessibility

- **UploadArea** — `role="button"`, `aria-label`, `tabIndex=0`, `focus-visible:ring` on dropzone and clear button
- **ProgressBar** — `role="progressbar"` with `aria-valuenow`, `aria-valuemin`, `aria-valuemax`
- **CompareSlider** — `role="group"` with descriptive `aria-label`, keyboard arrow hint in footer
- **ResultViewer** — `role="group"` on view mode toggle, `aria-pressed` on buttons, `loading="lazy"` on images
- All images have descriptive `alt` text

---

### Development & Local Run

```bash
# Terminal 1 — Python ML service
cd ml-service
uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2 — Node backend
cd backend-node
npm run dev                      # starts on :3000

# Terminal 3 — React frontend
cd frontend
npm install                      # first time only
npm run dev                      # starts on :5173
```

Open `http://localhost:5173` and upload a satellite image. The Vite dev proxy forwards `/api/*` requests to the Node backend transparently.

**Mock mode:** Set `VITE_MOCK_API=true` in `frontend/.env` and restart Vite to test the full UI flow with simulated delays and placeholder images — no backends required.

---

### Key Engineering Decisions

#### Q: Why pass data via react-router state instead of global state (Redux/Context)?

**Minimal footprint.** The data flow is strictly linear (Home → Processing → Results) with no shared state needed across unrelated components. Router state keeps each page self-contained and avoids boilerplate. If Phase 6 adds job history or multi-user features, a state manager can be introduced incrementally.

#### Q: Why does the progress bar simulate progress during GAN inference?

**User trust.** The backend processes images synchronously — there is no intermediate progress signal from the ML service. A frozen UI at 100% upload makes users think the app has crashed. The simulated animation (which slows exponentially) communicates "work is happening" while the backend blocks.

#### Q: Why is there a mock mode toggle?

**Dev velocity.** Starting three services (Python, Node, React) just to test a CSS change is slow. `VITE_MOCK_API=true` lets frontend developers iterate on styling, routing, and animations without any backend dependency.

#### Q: Why client-side AND server-side file validation?

**Defense in depth.** Client-side validation in `UploadArea` (50 MB, PNG/JPEG/TIFF) fails fast before wasting bandwidth. Server-side validation in `uploadValidator.js` (20 MB, same MIME types) is the security boundary — it cannot be bypassed by a crafted request. The tighter server limit (20 MB vs 50 MB) is intentional for the 4 GB GPU constraint.

---

## 8. Backend API Endpoints

| Method | Endpoint                        | Description                          |
|--------|---------------------------------|--------------------------------------|
| POST   | `/api/enhance`                  | Upload a satellite image for GAN enhancement (multipart, field: `image`) |
| GET    | `/outputs/<filename>`           | Retrieve a processed output image (static file) |
| GET    | `/health`                       | Health check (returns uptime, ML service URL) |

## 9. Environment Variables

> **Note:** This project is configured to run locally. Cloud/S3 variables are not required.

### Node Backend (`backend-node/.env`)
```env
PORT=3000
ML_SERVICE_URL=http://localhost:8000
UPLOAD_DIR=./uploads
OUTPUT_DIR=./outputs
```

### Python ML Service (`ml-service/.env`)
```env
PORT=8000
MODEL_DIR=./models_checkpoints
TMP_DIR=./tmp
LOG_LEVEL=INFO
GPU=0
```

### React Frontend (`frontend/.env`)
```env
VITE_API_BASE_URL=http://localhost:3000
VITE_MOCK_API=false
```

---

## 10. Getting Started (Local)

### Prerequisites

- Python 3.10+ with a virtual environment
- Node.js 18+
- Google Earth Engine account with a GCP project ([signup here](https://signup.earthengine.google.com/))
- Required Python packages: `earthengine-api`, `pandas`, `requests`, `opencv-python`

### Step 1: Authenticate Earth Engine
```bash
earthengine authenticate
```

### Step 2: Build the Dataset
```bash
cd Resolute
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install earthengine-api pandas requests opencv-python

# Download for a single location
python download_and_index.py --lat 28.61 --lon 77.21 --loc_id Urban001

# Full batch (all 13 locations, single year)
python batch_download.py

# Full batch (all locations, all years)
python year_wise_batch_download.py

# Split into train/val (15%, seed=42)
python split_dataset.py

# Generate super-resolution HR/LR pairs
python generate_sr_dataset.py
```

### Step 3: Download Model Checkpoints

The `models_checkpoints/` folder is excluded from git (6.44 GB). Download the pre-trained weights from Google Drive and place them in the project root:

📥 **[Download Model Checkpoints (Google Drive)](https://drive.google.com/drive/folders/1cOd8n6HV4sUq4JxiqjYMS-r7167sIcrI?usp=sharing)**

Expected structure after download:
```
models_checkpoints/
├── cloud_removal/
│   ├── best_psnr.pth
│   └── latest.pth
└── super_resolution/
    ├── best_psnr.pth
    └── latest.pth
```

### Step 4: Start ML Service
```bash
cd ml-service
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 4: Start Node Backend
```bash
cd backend-node
npm install
npm run dev      # Development (nodemon)
npm start        # Production
```

### Step 5: Start React Frontend
```bash
cd frontend
npm install
npm run dev      # Vite dev server on :5173
```

Open `http://localhost:5173` to use the full application. The Vite dev proxy forwards `/api/*` to the Node backend automatically.

> **Tip:** Set `VITE_MOCK_API=true` in `frontend/.env` to test the UI without running the ML service or Node backend.
