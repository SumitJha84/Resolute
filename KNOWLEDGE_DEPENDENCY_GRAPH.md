# Resolute — Knowledge & Dependency Graph (Context Handoff)

This file is designed to **preserve project context** across AI chats/accounts without scanning the whole repo. It is derived from `README.md` only.

## System overview (one paragraph)

**Resolute** is an end-to-end satellite image enhancement pipeline for Sentinel‑2 imagery: **Stage 1 Cloud Removal (Pix2Pix)** produces clear images, then **Stage 2 Super‑Resolution (SRGAN/SRResNet/ESRGAN-style)** enhances resolution. The project includes a **React (Vite/Tailwind) frontend**, a **Node/Express backend**, and a **Python/FastAPI ML microservice** that runs the inference pipeline and also houses training code/configs.

---

## Knowledge dependency graph (runtime)

```mermaid
flowchart LR
  U[User]
  FE[Frontend: React + Vite + Tailwind]
  BE[Backend: Node.js + Express]
  UP[(uploads/)]
  OUT[(outputs/)]
  MLS[ML Service: FastAPI (Python)]
  PRE[Preprocessing]
  INF[Inference pipeline\n(Stage 1 -> Stage 2)]
  CKPT[(models_checkpoints/)]

  U -->|Upload image| FE
  FE -->|POST /api/enhance\nmultipart field: image| BE
  BE -->|stores upload| UP
  BE -->|calls| MLS
  MLS --> PRE --> INF
  INF -->|load weights| CKPT
  INF -->|write enhanced result| OUT
  BE -->|serves static| OUT
  BE -->|returns enhanced URL / filename| FE
  FE -->|render compare slider| U
```

### Backend API surface (as documented)

- **`POST /api/enhance`**: upload image (multipart; field name **`image`**) and run enhancement synchronously.
- **`GET /outputs/<filename>`**: fetch processed image (static file).
- **`GET /health`**: liveness/health response (includes ML service URL / uptime per README).

---

## Knowledge dependency graph (training + data engineering)

```mermaid
flowchart TB
  GEE[Google Earth Engine API\nSentinel-2 SR Harmonized]
  DL[download_and_index.py\n(core downloader + CSV index)]
  B1[batch_download.py\n(13 locations, single year)]
  B2[year_wise_batch_download.py\n(multi-year)]
  DSCR[(dataset/cloud_removal/*\ncloudy/ clear/ metadata.csv)]
  SPLIT[split_dataset.py\n(relational 15% val split, seed=42)]
  DSSR[(dataset/super_resolution/*\nhr/ lr/ metadata.csv)]
  GENSR[generate_sr_dataset.py\n(4× bicubic degradation)]

  TR1[train_cloudremoval.py\n(Pix2Pix)]
  TR2a[train_sr.py --phase pretrain\n(SRResNet baseline)]
  TR2b[train_sr.py --phase finetune\n(SRGAN adversarial)]
  CFG1[configs/cloudremoval.yaml]
  CFG2[configs/sr.yaml]
  CKPT[(models_checkpoints/)]

  GEE --> DL --> DSCR
  B1 --> DL
  B2 --> DL

  DSCR --> SPLIT --> DSCR
  DSCR -->|clear images| GENSR --> DSSR

  CFG1 --> TR1 --> CKPT
  CFG2 --> TR2a --> CKPT
  CKPT --> TR2b --> CKPT
  DSSR --> TR2a
  DSSR --> TR2b
```

### Dataset invariants you should not break

- **Cloud removal dataset pairing is relational** via `dataset/cloud_removal/metadata.csv`.
  - The **validation split is done by clear-image ID**; if a clear image goes to `val/`, **all associated cloudy variants** must follow to avoid leakage and broken pairing.
- **Super-resolution dataset must preserve the same train/val boundaries** as cloud removal (“quarantine zone”).
- SR pairs are **filename-based 1:1 mapping** between `hr/` and `lr/` directories (no “middleman” CSV required for pairing logic, per README rationale).

---

## Codebase map (what each major area “means”)

### Frontend (`frontend/`)

- **Purpose**: UX for upload → progress → results compare.
- **Key files (as per README)**:
  - `src/components/UploadArea.jsx`: drag/drop, client-side validation, preview
  - `src/components/ProgressBar.jsx`: upload + simulated processing progress
  - `src/components/CompareSlider.jsx`: before/after slider
  - `src/components/ResultViewer.jsx`: view modes + download
  - `src/pages/Home.jsx` → `Processing.jsx` → `Results.jsx`: linear flow via router state
  - `src/services/api.js`: Axios wrappers for backend endpoints
- **Dev convenience**: Vite proxy `/api/*` → Node backend (`localhost:3000`).
- **Mock mode**: `VITE_MOCK_API=true` to run UI without services.

### Node backend (`backend-node/`)

- **Purpose**: HTTP boundary, upload validation/storage, orchestration to ML service, serve outputs.
- **Named modules (as per README)**:
  - `controllers/imageController.js`: upload & output retrieval
  - `routes/imageRoutes.js`: Express routes + multer config
  - `services/mlService.js`: talks to Python ML service
  - `middlewares/uploadValidator.js`: MIME/type + size validation
- **Directories**:
  - `uploads/`: stored incoming files (multer)
  - `outputs/`: processed results returned to user

### ML microservice (`ml-service/`)

- **Purpose**: FastAPI serving layer + shared model/training code.
- **Serving/inference**:
  - `main.py`: FastAPI app entry
  - `preprocessing/preprocess.py`: input sanitization/prep
  - `inference/pipeline.py`: pipeline wrapper consumed by FastAPI
- **Training layout (config-driven)**:
  - `configs/*.yaml`: hyperparameters, dataset paths, checkpoint rules
  - `data_loaders/*.py`: dataset parsing / pairing
  - `models/*.py`: architecture definitions only (no training logic)
  - `training/*.py`: loops, losses, metrics, checkpointing

---

## External dependencies (what the project “relies on”)

- **Data source**: Google Earth Engine + Sentinel‑2 (`COPERNICUS/S2_SR_HARMONIZED`)
- **ML**: Python 3.10+, PyTorch ecosystem (implied by structure), FastAPI + Uvicorn
- **Backend**: Node.js 18+, Express (implied), Multer
- **Frontend**: React 18, Vite, Tailwind, Axios, react-router-dom v6, react-dropzone, react-compare-slider, react-hot-toast

---

## Environment variables (runtime contracts)

### Backend (`backend-node/.env`)

- `PORT=3000`
- `ML_SERVICE_URL=http://localhost:8000`
- `UPLOAD_DIR=./uploads`
- `OUTPUT_DIR=./outputs`

### ML service (`ml-service/.env`)

- `PORT=8000`
- `MODEL_DIR=./models_checkpoints`
- `TMP_DIR=./tmp`
- `LOG_LEVEL=INFO`
- `GPU=0`

### Frontend (`frontend/.env`)

- `VITE_API_BASE_URL=http://localhost:3000`
- `VITE_MOCK_API=false`

---

## “What to tell another AI” (copy/paste capsule)

- Project: **Resolute** — Sentinel‑2 enhancement pipeline: **Pix2Pix cloud removal → SRGAN/SRResNet super‑resolution**.
- Runtime: **React(Vite/Tailwind)** → **Node/Express** (`POST /api/enhance`) → **FastAPI** inference pipeline → writes to `outputs/` → frontend shows before/after compare slider.
- Data engineering: **GEE downloader** builds `dataset/cloud_removal` with relational `metadata.csv`; **split by clear-image ID** to avoid leakage; SR dataset generated from clear images with **4× bicubic degradation**, preserving the same train/val quarantine.
- Training: `ml-service/configs/*.yaml` drive training loops (`train_cloudremoval.py`, `train_sr.py` pretrain/finetune) saving weights into `models_checkpoints/`.

