# Application-Level Temporal Verification Benchmark Report

> Generated directly by `scripts/evaluation/benchmark_temporal_verification.py` by replaying chronologically ordered unseen clips (`session_004` Val, `session_006` Test, and `72`-image unseen hard-negative holdout) through `YoloStepVerifier` and the exact leaky-bucket confirmation rules from `configs/figures/crane.json`.

## 1. Benchmark Setup

- **Model:** `checkpoints/yolo_runs/origami_yolo_run12_yolo11s-seg_v4_bg/weights/best.pt`
- **Device:** `cpu`
- **Thresholds:** `min_top_gap=12.0`, `step_min_confidences={'Chk1': 35.0, 'Chk2': 55.0, 'Chk3': 55.0, 'Chk4': 55.0, 'Chk5': 55.0, 'Chk6': 55.0}`
- **Ordered clip groups evaluated:** `116` (never frame-shuffled)
- **Delay conversion reference:** `5.0 FPS`

## 2. Sensitivity Sweep (`match_streak_required` = 2, 3, 4)

| Streak | Step Verification Accuracy | FAR (False Accept) | FRR (False Reject) | BG FP Clips | Wrong-Step FP Clips | Delay Frames (Mean / p95) | Est. Delay @ 5 FPS (Mean / p95) |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | 85.71% | 0.86% (1/116) | 33.75% (27/80) | 0/36 | 1/80 | 2.11 / 2.8 | 0.42s / 0.56s |
| `3` | 82.65% | 0.86% (1/116) | 41.25% (33/80) | 0/36 | 1/80 | 3.09 / 3.0 | 0.62s / 0.6s |
| `4` | 79.08% | 0.86% (1/116) | 50.00% (40/80) | 0/36 | 1/80 | 4.38 / 6.0 | 0.88s / 1.2s |

## 3. Metric Definitions

- **Step Verification Accuracy:** `(True Accepts + True Rejects) / Total Clips`
- **FAR (False Acceptance Rate):** `False Accepts / Negative Clips` (includes both pure BG/holdout clips and wrong-step clips)
- **FRR (False Rejection Rate):** `False Rejects / Positive Clips` (valid clips that failed to unlock before clip end)
- **Verification Delay:** Number of ordered frames from clip start until unlock under the leaky-bucket rule

> **Caveat:** Recorded clip groups are discrete sampled frames from `session_004`, `session_006`, and holdout videos rather than continuous 30 FPS webcam streams; clips shorter than `match_streak_required` frames cannot unlock by definition and contribute to FRR.
