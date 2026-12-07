# GamiSenpai

Real-time origami folding verification web application powered by YOLO11 Instance Segmentation and FastAPI.

The system guides users through traditional Japanese origami steps via webcam, validating each folding milestone in real time while ignoring hands, clothing, and background clutter.

---

## Quickstart

### 1. Prerequisites
- Python 3.10+ (CUDA GPU recommended for real-time inference)
- Node.js 18+ (required to build the TypeScript frontend bundle)

### 2. Setup Python Environment
```bash
# Clone repository
git clone https://github.com/Puwizz/GamiSenpai.git
cd GamiSenpai

# Create and activate virtual environment
python -m venv .venv

# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Build Frontend
`frontend/dist/` is not committed to Git, so build the web UI once before starting FastAPI:
```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Model Weights & Optional Media
Model weights (`*.pt`) are excluded from Git. Download `best.pt` from the project release / shared link *(TODO: add download link)* and place it in **any** of the following supported locations:

- **Default path (recommended):**
  ```text
  checkpoints/yolo_runs/origami_yolo_run12_yolo11s-seg_v4_bg/weights/best.pt
  ```
- **Fallback folders (auto-discovered by `FigureRegistry`):**
  ```text
  weights/checkpoints/best.pt
  # or
  weights/base/best.pt
  ```
- **Custom path override (environment variable):**
  ```powershell
  # Windows PowerShell
  $env:GAMISENPAI_MODEL_PATH = "path/to/best.pt"
  ```
  ```bash
  # macOS / Linux
  export GAMISENPAI_MODEL_PATH="path/to/best.pt"
  ```

> **Optional tutorial videos:** Place `step-1.mp4` through `step-6.mp4` in `frontend/public/videos/` (see `frontend/public/videos/README.md`). If omitted, the UI automatically falls back to the bundled static reference images in `frontend/public/references/`.

### 5. Run the Server
```bash
# Windows PowerShell
.\start_server.ps1

# Or run Uvicorn directly
python -m uvicorn app.app:app --host 127.0.0.1 --port 8000 --ws none --reload
```
Open **`http://localhost:8000`** in your browser.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Browser["Client (Browser - TypeScript SPA)"]
        Cam["Webcam 1280x720"]
        Tutor["TutorialCoordinator<br/>(Watch & Verify FSM)"]
        Video["VideoStepLoader<br/>(MP4 Loop + PNG Fallback)"]
        Engine["StepSessionEngine<br/>(Streak Gate x3)"]
        Canvas["AR Viewfinder HUD<br/>(Smooth Polygon Renderer)"]
    end

    subgraph Backend["Backend Gateway (FastAPI)"]
        API["POST /api/predict"]
        Media["StaticFiles<br/>(/videos, /references)"]
        Registry["Figure Registry<br/>(configs/figures/*.json)"]
    end

    subgraph ML["ML Engine (Ultralytics PyTorch)"]
        Verifier["YoloStepVerifier<br/>(YOLO11s-seg)"]
        Gating["3-Tier Gating<br/>(Conf 55% | Gap 8%)"]
    end

    Tutor -->|Watch Mode| Video
    Video -->|Stream MP4| Media
    Tutor -->|Verify Mode| Cam
    Cam -->|Frame Blob| Engine
    Engine -->|POST JPEG| API
    API --> Registry
    Registry --> Verifier
    Verifier --> Gating
    Gating -->|Masks + Detections| API
    API -->|HTTP 200 JSON| Engine
    Engine -->|Streak Confirmed| Tutor
    Engine -->|Draw AR Polygon| Canvas
```

### Dual-Stage Coaching & AR Viewfinder
- **Dual-Stage Workflow (Watch & Verify):**
  - **Watch & Fold Stage:** Interactive MP4 folding tutorial with speed controls (0.5x, 0.75x, 1.0x), seamless looping, and automatic fallback to static high-resolution PNG reference guides if media is unavailable.
  - **Show & Verify Stage:** Real-time webcam pipeline running a 1 FPS throttled loop with 3-hit confirmation streak accumulator.
- **Refined AR Polygon Viewfinder (`hud-overlay.ts`):**
  - **Clean Contours:** Directly draws the smooth segmentation polygon contour with anti-jitter epsilon filtering (`approxPolyDP`), omitting solid rectangular bounding box clutter.
  - **Friendly Coaching Labels:** Displays localized step guidance (e.g. `✓ ขั้นตอนที่ 2: Kite Folds (1/3)`, `จัดตำแหน่งกระดาษในกล้อง`) inside a glassmorphism pill badge with glowing status dot.
  - **Debug Telemetry Toggle:** Developer mode switch in toolbar to inspect raw confidence percentages and detector algorithms on demand.
- **Verification & Gating Logic:**
  - **Detector Gating (55%):** Filters out non-origami objects (clothes, furniture, hands). Anything below 55% is marked unrecognized.
  - **Ambiguity Gating (`top_gap` >= 8%):** If the difference between the top prediction and runner-up class is under 8%, the frame is flagged as ambiguous and rejected.
  - **Area Ratio Filter (`min_area_ratio` >= 1.5%):** Suppresses tiny spurious background noise.
  - **Streak Filter:** Requires 3 consecutive consistent prediction frames (`MATCH_STREAK_REQUIRED = 3`) before unlocking the next milestone.

---

## Model Benchmark (Run 12 — Clean v4 + Scene-Isolated Hard Negatives)

The production model is **YOLO11s-seg (Run 12)** trained on `data/origami_seg_v4_bg_balanced/` (2,464 unique images: 1,829 train [1,374 clean origami + 455 authentic hard-negative backgrounds, 24.9% BG], 356 val, 279 test) with **online augmentation only** and audited for **Zero Data Leakage** across physical sessions, video IDs (`VID_*`), and MD5 hashes.

### 1. Milestone Segmentation Performance (Run 12 on Unseen Test Set: `session_006` Glossy Floor Tiles)

| Milestone | Target Class | Mask mAP50 | Mask mAP50-95 |
|---|---|:---:|:---:|
| Step 1 | Chk1 (Square Base) | **99.50%** | 97.69% |
| Step 2 | Chk2 (Kite Folds) | **93.76%** | 81.35% |
| Step 3 | Chk3 (Bird Base Prep) | **99.48%** | 93.95% |
| Step 4 | Chk4 (Bird Base / Neck & Tail) | **93.11%** | 81.32% |
| Step 5 | Chk5 (Head Fold) | **88.01%** | 70.04% |
| Step 6 | Chk6 (Completed Crane) | **88.50%** | 79.88% |
| **Overall (Test)** | **session_006 Floor** | **`93.73%`** | **`84.04%`** |
| **Overall (Val)** | **session_004 Bedroom** | **`95.63%`** | **`90.43%`** |

- **Val Set (`session_004`):** Reached **95.63%** Mask mAP50 (**90.43%** mAP50-95), **97.82%** Precision, and **93.24%** Recall (`Chk4` improved from `66.57%` in Run 11 to **79.96%**).
- **Test Set (`session_006`) Trade-off:** Reached **93.73%** Mask mAP50 (**84.04%** mAP50-95) and **97.32%** Precision; Recall is **84.35%** (`-4.34%` vs Run 11's `88.69%`) as the model became more conservative against background clutter (`Chk5` has 15 test instances).
- **Inference Speed:** **7.9 ms per frame (~125 FPS)** measured for YOLO11s-seg (640x640) on NVIDIA GeForce RTX 5050 Laptop GPU.

### 2. Cross-Run Comparison (Run 10 vs Run 11 vs Run 12 — Post-Leakage-Audit)

| Metric | Run 10 (`v2`) | Run 11 (`v3`) | Run 12 (`v4`) | Run 12 vs Run 11 |
|---|:---:|:---:|:---:|---|
| **Val (`session_004`) Mask mAP50** | 93.83% | 91.49% | **95.63%** | **+4.14%** |
| **Val (`session_004`) Mask mAP50-95** | 89.09% | 85.95% | **90.43%** | **+4.48%** |
| **Val Precision / Recall** | 94.72% / 87.10% | 91.40% / 80.06% | **97.82% / 93.24%** | **+6.42% / +13.18%** |
| **Test (`session_006`) Mask mAP50** | 92.43% | 93.45% | **93.73%** | **+0.28%** |
| **Test (`session_006`) Mask mAP50-95** | 82.82% | **84.57%** | 84.04% | `-0.53%` |
| **Test Precision / Recall** | 91.53% / 87.16% | 90.99% / **88.69%** | **97.32%** / 84.35% | **+6.33%** P / `-4.34%` R |
| **Unseen BG Clean Rate (`@0.25` / `@0.50`)** | 95.24% / 100.00% *(21 imgs)* | 59.69% / 68.88% *(196 imgs)* | **100.0% / 100.0%** *(93 imgs)* | 0 detections on unseen holdout |
| **Max Negative Conf Observed** | 44.97% | 96.50% (`Chk1`) | **< 10.0%** *(0/93 at `conf >= 0.10`)* | Cleared `VID_20261205_155709` |

> **Hard-Negative Denominator Note:** Run 11 was audited against 196 unseen background frames (`0` train overlap), where blank paper on tile floor triggered `Chk1` at `96.50%`. For Dataset v4, 103 scene-isolated hard-negative frames were moved into Train, and Run 12 was evaluated on the remaining **93 strictly unseen frames** (**72 scene-isolated holdout frames** from `data/unseen_hard_negatives_v4_holdout/` + **21 Test BG frames**, `0` train overlap), producing `0` detections even at `conf >= 0.10`.

### 3. Empirical Evidence & Benchmark Artifacts

All empirical logs, evaluation reports, raw metrics, and training diagnostics are preserved under `docs/`:
- **Run 12 Benchmark Report (Production):** [`docs/ORIGAMI_YOLO_RUN12_YOLO11S-SEG_V4_BG_BENCHMARK_REPORT.md`](docs/ORIGAMI_YOLO_RUN12_YOLO11S-SEG_V4_BG_BENCHMARK_REPORT.md)
- **Run 12 Raw Metrics JSON:** [`docs/origami_yolo_run12_yolo11s-seg_v4_bg_metrics.json`](docs/origami_yolo_run12_yolo11s-seg_v4_bg_metrics.json)
- **Run 11 Benchmark Report & Metrics (Pre-v4 Audit):** [`docs/ORIGAMI_YOLO_RUN11_YOLO11S-SEG_V3_BG_BENCHMARK_REPORT.md`](docs/ORIGAMI_YOLO_RUN11_YOLO11S-SEG_V3_BG_BENCHMARK_REPORT.md) | [`docs/origami_yolo_run11_yolo11s-seg_v3_bg_metrics.json`](docs/origami_yolo_run11_yolo11s-seg_v3_bg_metrics.json)
- **Zero-Leakage Session Audit History:** [`docs/DATASET_SPLIT_AND_LEAKAGE_HISTORY.md`](docs/DATASET_SPLIT_AND_LEAKAGE_HISTORY.md)
- **Training Diagnostics & Visual Curves (Run 11 Baseline Artifacts):**
  - [Normalized Confusion Matrix](docs/assets/confusion_matrix_normalized.png)
  - [Training Metrics & Loss Curves (50 Epochs)](docs/assets/results.png)
  - [Mask Precision-Recall Curve](docs/assets/MaskPR_curve.png)
  - [Sample Milestone Validation Predictions](docs/assets/val_batch0_pred.jpg)

---

## Operational Scope & Out-of-Distribution Defense

- **Background Hardening:** Built-in negative-class supervision (0-byte labels) in Dataset v4 / Run 12 includes scene-isolated blank-paper and empty-hand hard negatives, eliminating false positives across 93 unseen holdout/test background frames (`0/93` detections at `conf >= 0.10`).
- **Out-of-Distribution Safeguards:**
  1. **Global Confidence Gating (55%):** Suppresses low-confidence background artifacts directly at the verifier layer.
  2. **Ambiguity Gating (`top_gap` >= 8%):** Prevents confused multi-class boundaries.
  3. **Sequential Step Lock:** Strict state-machine progression requiring the current milestone to be confirmed before unlocking subsequent steps.

---

## Adding New Figures

The backend dynamically registers all `.json` figure definitions from `configs/figures/` on startup. To add a new origami model, create a corresponding figure definition file (e.g., `frog.json`) specifying step milestones, target class labels, confidence thresholds, and model checkpoint path.

## Testing

```bash
# Run backend pytest suite (API, verifier, gating contracts)
pytest tests/ -v

# Run frontend tests and type checks (optional)
cd frontend
npm install
npm run typecheck
npm test
```

---

## Project Structure

```text
GamiSenpai/
├── app/                  # FastAPI web application
│   └── app.py            # API routes (/api/figures, /api/predict) & serves frontend/dist
├── configs/              # Configurations
│   ├── figures/          # Origami figure definitions (crane.json, frog.json)
│   └── *.yaml            # YOLO dataset training configs
├── frontend/             # TypeScript source code (Vite build)
│   └── src/              # Session engine, camera adapter, canvas HUD
├── src/                  # Core computer vision & verifier engine
│   ├── figure_registry.py # Dynamic figure definition registry & in-memory cache
│   ├── yolo_verifier.py  # YOLO11s-seg adapter and ambiguity gating
│   └── step_config.py    # Canonical step and class definitions
├── scripts/              # Automation and training scripts
│   ├── yolo/split_*.py   # Session-split dataset generators (Zero-Leakage audit)
│   └── yolo/train_*.py   # YOLO training runners (Windows CUDA stable)
├── checkpoints/          # Model weights directory (git-ignored)
└── tests/                # Automated pytest unit test suite
```

---

