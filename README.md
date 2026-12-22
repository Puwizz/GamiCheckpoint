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

### 6. Run with Docker (Recommended for Production)
The multi-stage [`Dockerfile`](Dockerfile) builds the Vite frontend bundle and runs the FastAPI runtime as a **non-root `appuser`** with `--ws none`, writable temp cache directories (`YOLO_CONFIG_DIR=/tmp/Ultralytics`, `MPLCONFIGDIR=/tmp/matplotlib`), and a built-in `/api/health` healthcheck.

```bash
docker compose up --build
```

[`docker-compose.yml`](docker-compose.yml) mounts weights and figure specs read-only (`./checkpoints:/app/checkpoints:ro`, `./configs:/app/configs:ro`) and exposes these environment variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_ENV` | `production` | Locks down dev endpoints (e.g. `?reload=true` returns HTTP 403) |
| `LOG_LEVEL` | `INFO` | Controls structured API logging verbosity |
| `CORS_ORIGINS` | *(empty)* | Comma-separated allowed origins for cross-origin deployments |
| `GAMISENPAI_MODEL_PATH` | *(empty)* | Optional override path for the active `.pt` model weights |
| `INFERENCE_LOCK_TIMEOUT_SECONDS` | `5.0` | Timeout waiting for the per-figure inference lock before returning HTTP `503` + `Retry-After: 1` |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Browser["Client (Browser - TypeScript SPA)"]
        Cam["Webcam 1280x720<br/>(640px JPEG q=0.7)"]
        Tutor["TutorialCoordinator<br/>(Watch & Verify FSM)"]
        Video["VideoStepLoader<br/>(MP4 Loop + PNG Fallback)"]
        Engine["StepSessionEngine<br/>(6-State FSM + Streak Gate x3)"]
        Client["VerificationApiClient<br/>(8s Timeout + Backoff + Retry-After)"]
        Canvas["AR Viewfinder HUD<br/>(Smooth Polygon Renderer)"]
    end

    subgraph Backend["Backend Gateway (FastAPI)"]
        API["POST /api/predict<br/>(Single-Decode ≤25MP + Per-Figure Lock)"]
        Headers["X-Request-ID &<br/>X-Process-Time-Ms"]
        Media["StaticFiles<br/>(/videos, /references)"]
        Registry["Figure Registry<br/>(configs/figures/*.json)"]
    end

    subgraph ML["ML Engine (Ultralytics PyTorch)"]
        Verifier["YoloStepVerifier<br/>(YOLO11s-seg)"]
        Gating["3-Tier Gating<br/>(Chk1 ≥35% | Chk2-6 ≥55% | Gap ≥12.0)"]
    end

    Tutor -->|Watch Mode| Video
    Video -->|Stream MP4| Media
    Tutor -->|Verify Mode| Cam
    Cam -->|Frame Blob| Engine
    Engine -->|POST JPEG| Client
    Client -->|HTTP Multipart| API
    API --> Headers
    API --> Registry
    Registry --> Verifier
    Verifier --> Gating
    Gating -->|Masks + Detections| API
    API -->|HTTP 200 JSON / 503 Busy| Client
    Client -->|Validated Payload| Engine
    Engine -->|Streak Confirmed| Tutor
    Engine -->|Draw AR Polygon| Canvas
```

### Dual-Stage Coaching & AR Viewfinder
- **Dual-Stage Workflow (Watch & Verify):**
  - **Watch & Fold Stage:** Interactive MP4 folding tutorial with speed controls (0.5x, 0.75x, 1.0x), seamless looping, and automatic fallback to static high-resolution PNG reference guides if media is unavailable.
  - **Show & Verify Stage:** Real-time webcam pipeline managed by an explicit 6-state `VerificationState` (`IDLE`, `DETECTING`, `WAITING`, `VERIFIED`, `REJECTED`, `ERROR`) with a 1 FPS polling loop and authoritative `match_streak_required = 3` fetched from `/api/figures/{id}`.
- **Resilient API Client (`verification-client.ts`):**
  - Wraps prediction requests with an 8-second timeout, bounded exponential backoff (`150 → 500 → 1500 → 3000 ms`), `Retry-After` header support, and strict JSON payload validation so transient network or lock-busy errors recover cleanly without false rejections.
- **Hardened FastAPI Gateway (`app/app.py`):**
  - Performs single-decode PIL validation with a **25 MP** pixel cap (`DecompressionBombError` → HTTP `400`), serializes inference with a per-figure `threading.Lock` (timeout → HTTP `503` + `Retry-After: 1`), and emits structured logs with validated `X-Request-ID` and `X-Process-Time-Ms` headers.
- **Refined AR Polygon Viewfinder (`hud-overlay.ts`):**
  - **Clean Contours:** Directly draws the smooth segmentation polygon contour with anti-jitter epsilon filtering (`approxPolyDP`), omitting solid rectangular bounding box clutter.
  - **Friendly Coaching Labels:** Displays localized step guidance (e.g. `✓ ขั้นตอนที่ 2: Kite Folds (1/3)`, `จัดตำแหน่งกระดาษในกล้อง`) inside a glassmorphism pill badge with glowing status dot.
  - **Debug Telemetry Toggle:** Developer mode switch in toolbar to inspect raw confidence percentages and detector algorithms on demand.
- **Verification & Gating Logic (`configs/figures/crane.json`):**
  - **Per-Step Confidence Gating:** `Chk1 >= 35%`, `Chk2–Chk6 >= 55%` (authoritative values served via `/api/figures/{id}` `recognition_thresholds`).
  - **Ambiguity Gating (`min_top_gap >= 12.0`):** If the margin between the top prediction and runner-up class is below `12.0` percentage points, the frame is flagged as ambiguous and rejected.
  - **Area Ratio Filter (`min_area_ratio >= 1.5%`):** Suppresses tiny spurious background noise.
  - **Streak Filter:** Requires 3 consecutive consistent prediction frames (`match_streak_required = 3`) before unlocking the next milestone.

---

## Benchmarks (Three-Level Evaluation)

All metrics are generated by reproducible scripts under `scripts/evaluation/` and measured against real unseen splits or the live FastAPI application (zero fabricated values).

### Level 1 — Model Benchmark (Run 12: Clean v4 + Scene-Isolated Hard Negatives)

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

### 3. Error Analysis & Empirical Artifacts (P1.1)

- **Error Analysis & Failure Gallery (Run 12):** [`docs/FAILURE_ANALYSIS.md`](docs/FAILURE_ANALYSIS.md) | [`docs/run12_error_analysis.json`](docs/run12_error_analysis.json)
  - Strong confidence separation across Val + Test + Holdout: **TP (`n=551`) mean `0.9161` / median `0.9418`** vs **FP (`n=38`) mean `0.5844` / median `0.5983`** (`0/72` FPs on unseen holdout @ `conf=0.25`).
  - **Key Data Quality Finding (Gallery #5):** `session_004_train_blkwin_daylight__129__VID_20260827_140506_20260902_210627_331.jpg` contains **7 duplicate `Chk4` GT annotations** vs 1 prediction `Chk4(93.0%)`, directly contributing to `Chk4`'s lower Val `mAP50` (`79.96%`).
- **Run 12 Benchmark Report (Production):** [`docs/ORIGAMI_YOLO_RUN12_YOLO11S-SEG_V4_BG_BENCHMARK_REPORT.md`](docs/ORIGAMI_YOLO_RUN12_YOLO11S-SEG_V4_BG_BENCHMARK_REPORT.md) | [`docs/origami_yolo_run12_yolo11s-seg_v4_bg_metrics.json`](docs/origami_yolo_run12_yolo11s-seg_v4_bg_metrics.json)
- **Run 11 Benchmark Report & Metrics (Pre-v4 Audit):** [`docs/ORIGAMI_YOLO_RUN11_YOLO11S-SEG_V3_BG_BENCHMARK_REPORT.md`](docs/ORIGAMI_YOLO_RUN11_YOLO11S-SEG_V3_BG_BENCHMARK_REPORT.md) | [`docs/origami_yolo_run11_yolo11s-seg_v3_bg_metrics.json`](docs/origami_yolo_run11_yolo11s-seg_v3_bg_metrics.json)
- **Zero-Leakage Session Audit History:** [`docs/DATASET_SPLIT_AND_LEAKAGE_HISTORY.md`](docs/DATASET_SPLIT_AND_LEAKAGE_HISTORY.md)
- **Run 12 Visual Diagnostics:**
  - [Run 12 Normalized Confusion Matrix](docs/assets/run12_confusion_matrix_normalized.png)
  - [Run 12 Confidence Distribution](docs/assets/run12_confidence_distribution.png)
- **Training Diagnostics & Visual Curves (Run 11 Baseline Artifacts):**
  - [Normalized Confusion Matrix](docs/assets/confusion_matrix_normalized.png)
  - [Training Metrics & Loss Curves (50 Epochs)](docs/assets/results.png)
  - [Mask Precision-Recall Curve](docs/assets/MaskPR_curve.png)
  - [Sample Milestone Validation Predictions](docs/assets/val_batch0_pred.jpg)

---

### Level 2 — Application-Level Temporal Verification Benchmark (P1.2)

Replays `102` chronologically ordered clip groups (`36` BG + `66` wrong-step negative trials, `66` positive trials = `168` total trials) through `StepVerifier` conditioned strictly on the **target step under test** (zero GT leakage; BG tested against all 6 steps).

| Streak (`k`) | Accuracy (All) | FAR (All) | FAR (`len>=k`) | FRR (All) | FRR (`len>=k`) | BG FP | Wrong-Step FP | Delay Frames (Mean / p95) | Est. @ 5 FPS (Mean / p95) |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | 94.05% | 0.98% (1/102) | 1.25% (80 clips) | 13.64% (9/66) | 5.00% (60 clips) | 0/36 | 1/66 | 2.21 / 4.0 | 0.44s / 0.8s |
| **`3` *(prod)*** | **90.48%** | **0.98% (1/102)** | **1.67% (60 clips)** | **22.73% (15/66)** | **7.27% (55 clips)** | **0/36** | **1/66** | **3.22 / 5.0** | **0.64s / 1.0s** |
| `4` | 85.71% | 0.98% (1/102) | 1.96% (51 clips) | 34.85% (23/66) | 6.52% (46 clips) | 0/36 | 1/66 | 4.37 / 6.0 | 0.87s / 1.2s |

Report & raw JSON: [`docs/APPLICATION_BENCHMARK_REPORT.md`](docs/APPLICATION_BENCHMARK_REPORT.md) | [`docs/application_benchmark_metrics.json`](docs/application_benchmark_metrics.json)

---

### Level 3 — System-Level Performance Benchmark (P1.3 — Solo CPU Run)

Measured solo (no CPU contention) on Windows 10, Python `3.11.0`, PyTorch `2.12.0+cpu`, using `5` warm-up + `30` measured origami-only `640px` JPEG uploads (avg `7547.2 bytes`, excluding `bg_*`).

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| JPEG Decode (`PIL.Image.open` + `RGB`) | 1.02 | 0.84 | 1.50 | 3.31 | 0.60 | 4.01 |
| YOLO Detect + `_refine_polygon` | 216.39 | 177.41 | 474.61 | 637.87 | 168.73 | 704.13 |
| FastAPI `X-Process-Time-Ms` | 189.94 | 180.36 | 232.74 | 282.90 | 164.73 | 298.24 |
| End-to-End API Roundtrip (`TestClient`) | 191.14 | 181.57 | 234.08 | 284.13 | 166.42 | 299.34 |

- **Effective FPS (Sequential Polling):** `5.23 FPS` | **Error Rate:** `0.0% (0/30)` | **Process RSS:** `223.78 MB → 538.56 MB`
- Report & raw JSON: [`docs/SYSTEM_PERFORMANCE_BENCHMARK.md`](docs/SYSTEM_PERFORMANCE_BENCHMARK.md) | [`docs/system_performance_metrics.json`](docs/system_performance_metrics.json)

---

## Operational Scope & Out-of-Distribution Defense

- **Background Hardening:** Built-in negative-class supervision (0-byte labels) in Dataset v4 / Run 12 includes scene-isolated blank-paper and empty-hand hard negatives, eliminating false positives across 93 unseen holdout/test background frames (`0/93` detections at `conf >= 0.10`).
- **Out-of-Distribution Safeguards:**
  1. **Per-Step Confidence Gating:** `Chk1 >= 35%`, `Chk2–Chk6 >= 55%` (defined in `configs/figures/crane.json` and served authoritatively to the frontend).
  2. **Ambiguity Gating (`min_top_gap >= 12.0`):** Prevents confused multi-class boundaries.
  3. **Sequential Step Lock:** Strict state-machine progression requiring `match_streak_required = 3` consecutive confirmations before unlocking subsequent steps.

---

## Adding New Figures

The backend dynamically registers all `.json` figure definitions from `configs/figures/` on startup. To add a new origami model, create a corresponding figure definition file (e.g., `frog.json`) specifying step milestones, target class labels, confidence thresholds, and model checkpoint path.

## Testing

```bash
# Run backend pytest suite (171 tests: API, verifier, gating, evaluation scripts)
pytest tests/ -v

# Run frontend typecheck, Vitest unit suite (98 tests), and production build
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

---

## Project Structure

```text
GamiSenpai/
├── app/                     # FastAPI web application
│   └── app.py               # API routes (/api/figures, /api/predict, /api/health, /api/model-info)
├── configs/                 # Configurations
│   ├── figures/             # Origami figure definitions (crane.json, frog.json)
│   └── *.yaml               # Portable YOLO dataset configs (data/... relative paths)
├── docs/                    # Benchmarks, audits, failure gallery & architecture docs
│   ├── FAILURE_ANALYSIS.md
│   ├── APPLICATION_BENCHMARK_REPORT.md
│   ├── SYSTEM_PERFORMANCE_BENCHMARK.md
│   ├── *_metrics.json
│   └── assets/              # Diagnostic charts & failure_cases/*.jpg gallery
├── frontend/                # TypeScript source code (Vite build)
│   └── src/                 # Session engine, verification-client.ts, camera adapter, canvas HUD
├── src/                     # Core computer vision & verifier engine
│   ├── figure_registry.py   # Dynamic figure definition registry & in-memory cache
│   ├── inference.py         # Frame readiness gate, StepVerifier & adapters
│   ├── yolo_verifier.py     # YOLO11s-seg adapter and ambiguity gating
│   └── step_config.py       # Canonical step and class definitions
├── scripts/                 # Automation, dataset, evaluation & training scripts
│   ├── path_utils.py        # Shared portable path helper
│   ├── dataset/             # Session-split & hard-negative dataset builders
│   ├── evaluation/          # Model error analysis, temporal & system benchmarks
│   └── training/            # YOLO training runners
├── checkpoints/             # Model weights directory (git-ignored, mounted at runtime)
├── Dockerfile               # Multi-stage build (Node 20 + Python 3.11 non-root appuser)
├── docker-compose.yml       # Production runtime compose configuration
└── tests/                   # Automated pytest suite (171 tests)
```

---

