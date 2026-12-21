# Application-Level Temporal Verification Benchmark Report

> Generated directly by `scripts/evaluation/benchmark_temporal_verification.py` by caching raw YOLO detections once per frame and replaying each chronologically ordered unseen clip (`session_004` Val, `session_006` Test, and `72`-image unseen hard-negative holdout) through `StepVerifier` conditioned strictly on the **target step under test** (zero GT leakage; BG clips tested against all 6 steps).

## 1. Benchmark Setup

- **Model:** `checkpoints/yolo_runs/origami_yolo_run12_yolo11s-seg_v4_bg/weights/best.pt`
- **Device:** `cpu`
- **Thresholds:** `min_top_gap=12.0`, `step_min_confidences={'Chk1': 35.0, 'Chk2': 55.0, 'Chk3': 55.0, 'Chk4': 55.0, 'Chk5': 55.0, 'Chk6': 55.0}`
- **Ordered clip groups evaluated:** `102` (never frame-shuffled)
- **Delay conversion reference:** `5.0 FPS`

## 2. Sensitivity Sweep (`match_streak_required` = 2, 3, 4)

| Streak | Accuracy (All) | FAR (All) | FAR (Eligible `len>=k`) | FRR (All) | FRR (Eligible `len>=k`) | BG FP Clips | Wrong-Step FP Clips | Delay Frames (Mean / p95) | Est. Delay @ 5 FPS (Mean / p95) |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | 94.05% | 0.98% (1/102) | 1.25% (80 clips) | 13.64% (9/66) | 5.00% (60 clips) | 0/36 (elig: 20) | 1/66 | 2.21 / 4.0 | 0.44s / 0.8s |
| `3` | 90.48% | 0.98% (1/102) | 1.67% (60 clips) | 22.73% (15/66) | 7.27% (55 clips) | 0/36 (elig: 5) | 1/66 | 3.22 / 5.0 | 0.64s / 1.0s |
| `4` | 85.71% | 0.98% (1/102) | 1.96% (51 clips) | 34.85% (23/66) | 6.52% (46 clips) | 0/36 (elig: 5) | 1/66 | 4.37 / 6.0 | 0.87s / 1.2s |

## 3. Metric Definitions

- **Step Verification Accuracy:** `(True Accepts + True Rejects) / Total Clips`
- **FAR (False Acceptance Rate):** `False Accepts / Negative Clips` (includes both pure BG/holdout clips and wrong-step clips)
- **FRR (False Rejection Rate):** `False Rejects / Positive Clips` (valid clips that failed to unlock before clip end)
- **Verification Delay:** Number of ordered frames from clip start until unlock under the leaky-bucket rule

> **Caveat:** Recorded clip groups are discrete sampled frames from `session_004`, `session_006`, and holdout videos rather than continuous 30 FPS webcam streams; clips shorter than `match_streak_required` frames cannot unlock by definition and contribute to FRR.
