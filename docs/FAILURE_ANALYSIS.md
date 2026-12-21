# Run 12 (`v4`) Model Error Analysis & Failure Case Gallery

> Generated directly by `scripts/evaluation/analyze_run_errors.py` against real unseen splits (`session_004` Val, `session_006` Test, and `72`-image unseen hard-negative holdout) at `conf=0.25`, `IoU=0.50`.

## 1. Visual Diagnostics (Run 12)

![Run 12 Normalized Confusion Matrix](assets/run12_confusion_matrix_normalized.png)

![Run 12 Confidence Distribution and Recall](assets/run12_confidence_distribution.png)

## 2. Confidence Distribution Summary (Val + Test + Holdout)

| Bucket | Count | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| **TP** | 551 | 0.9161 | 0.9418 | 0.3006 | 0.9726 |
| **FP** | 38 | 0.5844 | 0.5983 | 0.2542 | 0.8999 |

## 3. Per-Class Error Breakdown

> Per-class `FN = GT - TP` so `TP + FN == GT` holds strictly (wrong-class predictions count as both an `FP` for the predicted class and an `FN` for the true class).

### Validation Set (`session_004`, 356 images — daylight bedroom + 25 BG)

| Class | GT | TP | FP | FN | Precision | Recall | Mask mAP50 | Mask mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Chk1` | 44 | 44 | 0 | 0 | 100.00% | 100.00% | 99.50% | 99.50% |
| `Chk2` | 53 | 51 | 3 | 2 | 94.44% | 96.23% | 99.32% | 97.10% |
| `Chk3` | 65 | 60 | 3 | 5 | 95.24% | 92.31% | 98.60% | 91.90% |
| `Chk4` | 53 | 40 | 5 | 13 | 88.89% | 75.47% | 79.96% | 74.62% |
| `Chk5` | 56 | 52 | 3 | 4 | 94.55% | 92.86% | 98.88% | 93.42% |
| `Chk6` | 73 | 71 | 3 | 2 | 95.95% | 97.26% | 97.50% | 86.05% |

- **Failure counts:** `{"FP_DUPLICATE_OR_LOCALIZATION": 8, "FP_WRONG_CLASS": 8, "FN_MISSED": 10}`

### Test Set (`session_006`, 279 images — glossy floor tiles + 21 BG)

| Class | GT | TP | FP | FN | Precision | Recall | Mask mAP50 | Mask mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Chk1` | 36 | 36 | 1 | 0 | 97.30% | 100.00% | 99.50% | 97.69% |
| `Chk2` | 64 | 52 | 4 | 12 | 92.86% | 81.25% | 93.76% | 81.35% |
| `Chk3` | 83 | 79 | 2 | 4 | 97.53% | 95.18% | 99.48% | 93.95% |
| `Chk4` | 33 | 23 | 1 | 10 | 95.83% | 69.70% | 93.11% | 81.32% |
| `Chk5` | 15 | 13 | 10 | 2 | 56.52% | 86.67% | 88.01% | 70.04% |
| `Chk6` | 34 | 30 | 3 | 4 | 90.91% | 88.24% | 88.50% | 79.88% |

- **Failure counts:** `{"FP_DUPLICATE_OR_LOCALIZATION": 3, "FN_MISSED": 13, "FP_WRONG_CLASS": 16}`

### Unseen Holdout Hard Negatives (72 images)

- **False Positives @ `conf=0.25`:** `0 / 72`
- **Failure counts:** `{}`

## 4. Failure Case Gallery

### 1. `VAL` — `FP_WRONG_CLASS`
- **Image:** `session_004_train_blkwin_daylight__004__VID_20260827_162558_20260902_210842_125.jpg`
- **GT:** `['Chk5']` | **Pred:** `['Chk4(79.5%)']`

![FP_WRONG_CLASS](assets/failure_cases/01_val_fp_wrong_class.jpg)

### 2. `VAL` — `FN_MISSED`
- **Image:** `session_004_train_blkwin_daylight__164__VID_20260828_112243_20260902_211429_017.jpg`
- **GT:** `['Chk6', 'Chk6']` | **Pred:** `['Chk6(94.0%)']`

![FN_MISSED](assets/failure_cases/02_val_fn_missed.jpg)

### 3. `VAL` — `FP_DUPLICATE_OR_LOCALIZATION`
- **Image:** `session_004_train_blkwin_daylight__003__VID_20260827_162558_20260902_210841_751.jpg`
- **GT:** `['Chk5']` | **Pred:** `['Chk5(91.2%)', 'Chk4(64.1%)']`

![FP_DUPLICATE_OR_LOCALIZATION](assets/failure_cases/03_val_fp_duplicate_or_localization.jpg)

### 4. `VAL` — `FP_WRONG_CLASS`
- **Image:** `session_004_train_blkwin_daylight__164__VID_20260827_140741_20260902_210645_917.jpg`
- **GT:** `['Chk4']` | **Pred:** `['Chk5(79.2%)']`

![FP_WRONG_CLASS](assets/failure_cases/04_val_fp_wrong_class.jpg)

### 5. `VAL` — `FN_MISSED`
- **Image:** `session_004_train_blkwin_daylight__129__VID_20260827_140506_20260902_210627_331.jpg`
- **GT:** `['Chk4', 'Chk4', 'Chk4', 'Chk4', 'Chk4', 'Chk4', 'Chk4']` | **Pred:** `['Chk4(93.0%)']`

![FN_MISSED](assets/failure_cases/05_val_fn_missed.jpg)

### 6. `VAL` — `FP_DUPLICATE_OR_LOCALIZATION`
- **Image:** `session_004_train_blkwin_daylight__084__VID_20260827_140416_20260902_210600_939.jpg`
- **GT:** `['Chk4']` | **Pred:** `['Chk4(88.8%)', 'Chk5(26.6%)']`

![FP_DUPLICATE_OR_LOCALIZATION](assets/failure_cases/06_val_fp_duplicate_or_localization.jpg)

### 7. `VAL` — `FP_WRONG_CLASS`
- **Image:** `session_004_train_blkwin_daylight__252__VID_20260826_130725_20260902_210153_574.jpg`
- **GT:** `['Chk2']` | **Pred:** `['Chk6(66.9%)']`

![FP_WRONG_CLASS](assets/failure_cases/07_val_fp_wrong_class.jpg)

### 8. `VAL` — `FN_MISSED`
- **Image:** `session_004_train_blkwin_daylight__134__VID_20260827_140506_20260902_210629_966.jpg`
- **GT:** `['Chk4', 'Chk4']` | **Pred:** `['Chk4(91.8%)']`

![FN_MISSED](assets/failure_cases/08_val_fn_missed.jpg)

### 9. `VAL` — `FP_DUPLICATE_OR_LOCALIZATION`
- **Image:** `session_004_train_blkwin_daylight__133__VID_20260826_125316_20260902_210049_045.jpg`
- **GT:** `['Chk2']` | **Pred:** `['Chk2(87.1%)', 'Chk3(42.5%)']`

![FP_DUPLICATE_OR_LOCALIZATION](assets/failure_cases/09_val_fp_duplicate_or_localization.jpg)

### 10. `VAL` — `FP_WRONG_CLASS`
- **Image:** `session_004_train_blkwin_daylight__034__HnVideoEditor_2026_08_26_151202422_20260902_210238_113.jpg`
- **GT:** `['Chk3']` | **Pred:** `['Chk2(62.9%)']`

![FP_WRONG_CLASS](assets/failure_cases/10_val_fp_wrong_class.jpg)
