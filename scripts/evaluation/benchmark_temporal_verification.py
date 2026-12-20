"""
Application-level temporal verification benchmark measuring Accuracy, FAR, FRR, and Verification Delay.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scripts.evaluation.analyze_run_errors import CLASS_NAMES, parse_yolo_seg_label
from scripts.path_utils import load_dataset_root_from_yaml, resolve_project_path
from yolo_verifier import YoloStepVerifier

DEFAULT_FIGURE_CFG = "configs/figures/crane.json"
DEFAULT_DATA = "configs/origami_seg_v4_bg_balanced.yaml"
DEFAULT_HOLDOUT = "data/unseen_hard_negatives_v4_holdout"


def extract_clip_and_frame_key(filename: str) -> Tuple[str, int]:
    """Group frames into chronological recording clips without cross-clip mixing."""
    stem = Path(filename).stem
    vid_match = re.search(r"(VID_\d{8}_\d{6})", stem)
    frame_match = re.search(r"_f(\d+)", stem)
    if vid_match:
        clip_id = vid_match.group(1)
        if frame_match:
            return clip_id, int(frame_match.group(1))
        trailing_match = re.search(r"_(\d+)$", stem)
        return clip_id, int(trailing_match.group(1)) if trailing_match else 0

    bg_match = re.search(r"(bg_session_\d+[^_]*(?:_[^_]+)*?_v\d+)", stem)
    if bg_match:
        clip_id = bg_match.group(1)
        return clip_id, int(frame_match.group(1)) if frame_match else 0

    digits = re.findall(r"\d+", stem)
    return stem, int(digits[-1]) if digits else 0


def replay_clip_temporal(
    frame_predictions: List[dict],
    target_step: int,
    match_streak_required: int = 3,
    min_confidence: float = 55.0,
    min_top_gap: float = 12.0,
) -> dict:
    """Replay ordered predictions through StepSessionEngine leaky-bucket confirmation rules."""
    streak = 0
    for idx, pred in enumerate(frame_predictions):
        recognized = bool(pred.get("recognized"))
        step_num = pred.get("step_number")
        conf = float(pred.get("confidence") or 0.0)
        top_gap = float(pred.get("top_gap") or 0.0)

        if not recognized or step_num != target_step:
            streak = max(0, streak - 1)
            continue

        streak = min(match_streak_required, streak + 1)
        if streak >= match_streak_required:
            if conf >= min_confidence and top_gap >= min_top_gap:
                return {
                    "unlocked": True,
                    "unlock_frame_idx": idx,
                    "delay_frames": idx + 1,
                }
            streak = max(0, streak - 1)

    return {
        "unlocked": False,
        "unlock_frame_idx": None,
        "delay_frames": None,
    }


def summarize_temporal_metrics(
    positive_results: List[dict],
    negative_results: List[dict],
    fps_estimate: float = 5.0,
) -> dict:
    """Aggregate clip-level Step Verification Accuracy, FAR, FRR, and Verification Delay."""
    pos_total = len(positive_results)
    neg_total = len(negative_results)
    true_accepts = sum(1 for r in positive_results if r["unlocked"])
    false_rejects = pos_total - true_accepts
    false_accepts = sum(1 for r in negative_results if r["unlocked"])
    true_rejects = neg_total - false_accepts

    total_clips = pos_total + neg_total
    accuracy = ((true_accepts + true_rejects) / total_clips * 100.0) if total_clips > 0 else 0.0
    far = (false_accepts / neg_total * 100.0) if neg_total > 0 else 0.0
    frr = (false_rejects / pos_total * 100.0) if pos_total > 0 else 0.0
    completion_rate = (true_accepts / pos_total * 100.0) if pos_total > 0 else 0.0

    delays = [r["delay_frames"] for r in positive_results if r["unlocked"] and r["delay_frames"] is not None]
    mean_delay_frames = float(np.mean(delays)) if delays else None
    p95_delay_frames = float(np.percentile(delays, 95)) if delays else None
    mean_delay_sec = (mean_delay_frames / fps_estimate) if (mean_delay_frames is not None and fps_estimate > 0) else None
    p95_delay_sec = (p95_delay_frames / fps_estimate) if (p95_delay_frames is not None and fps_estimate > 0) else None

    return {
        "positive_clips": pos_total,
        "negative_clips": neg_total,
        "true_accepts": true_accepts,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "true_rejects": true_rejects,
        "step_verification_accuracy_pct": round(accuracy, 2),
        "far_pct": round(far, 2),
        "frr_pct": round(frr, 2),
        "milestone_completion_rate_pct": round(completion_rate, 2),
        "mean_delay_frames": round(mean_delay_frames, 2) if mean_delay_frames is not None else None,
        "p95_delay_frames": round(p95_delay_frames, 2) if p95_delay_frames is not None else None,
        "mean_delay_sec_at_fps": round(mean_delay_sec, 2) if mean_delay_sec is not None else None,
        "p95_delay_sec_at_fps": round(p95_delay_sec, 2) if p95_delay_sec is not None else None,
    }


def _collect_clip_frames(
    images_dir: Path,
    labels_dir: Optional[Path],
    split_name: str,
) -> Dict[Tuple[str, str, Optional[int]], List[Tuple[int, Path]]]:
    grouped: Dict[Tuple[str, str, Optional[int]], List[Tuple[int, Path]]] = defaultdict(list)
    for img_path in sorted(images_dir.glob("*.*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        clip_id, frame_idx = extract_clip_and_frame_key(img_path.name)
        gt_step: Optional[int] = None
        if labels_dir is not None:
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            items = parse_yolo_seg_label(lbl_path, 1, 1)
            if items:
                gt_step = items[0][0] + 1
        grouped[(split_name, clip_id, gt_step)].append((frame_idx, img_path))

    for key in grouped:
        grouped[key].sort(key=lambda pair: (pair[0], pair[1].name))
    return grouped


def parse_args():
    parser = argparse.ArgumentParser(description="Temporal verification benchmark for GamiSenpai.")
    parser.add_argument("--figure-config", type=str, default=DEFAULT_FIGURE_CFG)
    parser.add_argument("--data", type=str, default=DEFAULT_DATA)
    parser.add_argument("--holdout-dir", type=str, default=DEFAULT_HOLDOUT)
    parser.add_argument("--fps-estimate", type=float, default=5.0)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    fig_cfg_path = resolve_project_path(args.figure_config, root=ROOT)
    fig_cfg = json.loads(fig_cfg_path.read_text(encoding="utf-8"))
    model_path = resolve_project_path(fig_cfg["model_path"], root=ROOT)
    data_yaml = resolve_project_path(args.data, root=ROOT)
    holdout_dir = resolve_project_path(args.holdout_dir, root=ROOT)
    dataset_root = load_dataset_root_from_yaml(
        data_yaml,
        default_root=ROOT / "data" / "origami_seg_v4_bg_balanced",
        root=ROOT,
    )

    step_min_conf = {
        s["class_name"]: float(s["min_confidence"])
        for s in fig_cfg.get("steps", [])
        if "class_name" in s and "min_confidence" in s
    }
    min_top_gap = float(fig_cfg.get("min_top_gap", 12.0))
    conf_threshold = float(fig_cfg.get("conf_threshold", 0.55))

    verifier = YoloStepVerifier(
        model_path=str(model_path),
        classes=tuple(CLASS_NAMES),
        conf_threshold=conf_threshold,
        min_top_gap=min_top_gap,
        step_min_confidences=step_min_conf,
        imgsz=int(fig_cfg.get("imgsz", 640)),
        device=device,
    )

    all_groups: Dict[Tuple[str, str, Optional[int]], List[Tuple[int, Path]]] = {}
    all_groups.update(_collect_clip_frames(dataset_root / "images" / "val", dataset_root / "labels" / "val", "val"))
    all_groups.update(_collect_clip_frames(dataset_root / "images" / "test", dataset_root / "labels" / "test", "test"))
    all_groups.update(_collect_clip_frames(holdout_dir, None, "holdout"))

    print(f"[INFO] Replaying {len(all_groups)} ordered clip groups on device={device}...")
    clip_predictions: Dict[Tuple[str, str, Optional[int]], List[dict]] = {}

    for key, frame_pairs in sorted(all_groups.items()):
        split_name, clip_id, gt_step = key
        preds: List[dict] = []
        for _frame_idx, img_path in frame_pairs:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            expected = gt_step if gt_step is not None else 1
            res = verifier.verify_bgr(frame, expected_step=expected).to_dict()
            preds.append(res)
        if preds:
            clip_predictions[key] = preds

    sweep_results = {}
    for streak_req in (2, 3, 4):
        pos_results: List[dict] = []
        neg_bg_results: List[dict] = []
        neg_wrong_step_results: List[dict] = []

        for (split_name, clip_id, gt_step), preds in clip_predictions.items():
            if gt_step is not None:
                target_conf = step_min_conf.get(f"Chk{gt_step}", 55.0)
                pos_out = replay_clip_temporal(
                    preds,
                    target_step=gt_step,
                    match_streak_required=streak_req,
                    min_confidence=target_conf,
                    min_top_gap=min_top_gap,
                )
                pos_out.update({"split": split_name, "clip_id": clip_id, "step": gt_step, "frames": len(preds)})
                pos_results.append(pos_out)

                wrong_step = (gt_step % len(CLASS_NAMES)) + 1
                wrong_conf = step_min_conf.get(f"Chk{wrong_step}", 55.0)
                wrong_out = replay_clip_temporal(
                    preds,
                    target_step=wrong_step,
                    match_streak_required=streak_req,
                    min_confidence=wrong_conf,
                    min_top_gap=min_top_gap,
                )
                wrong_out.update({"split": split_name, "clip_id": clip_id, "gt_step": gt_step, "target_step": wrong_step})
                neg_wrong_step_results.append(wrong_out)
            else:
                bg_out = replay_clip_temporal(
                    preds,
                    target_step=1,
                    match_streak_required=streak_req,
                    min_confidence=step_min_conf.get("Chk1", 35.0),
                    min_top_gap=min_top_gap,
                )
                bg_out.update({"split": split_name, "clip_id": clip_id, "frames": len(preds)})
                neg_bg_results.append(bg_out)

        all_neg = neg_bg_results + neg_wrong_step_results
        summary = summarize_temporal_metrics(pos_results, all_neg, fps_estimate=args.fps_estimate)
        summary["bg_false_accepts"] = sum(1 for r in neg_bg_results if r["unlocked"])
        summary["bg_clips"] = len(neg_bg_results)
        summary["wrong_step_false_accepts"] = sum(1 for r in neg_wrong_step_results if r["unlocked"])
        summary["wrong_step_clips"] = len(neg_wrong_step_results)
        sweep_results[str(streak_req)] = summary

    payload = {
        "model": fig_cfg["model_path"],
        "device": device,
        "min_top_gap": min_top_gap,
        "step_min_confidences": step_min_conf,
        "fps_estimate": args.fps_estimate,
        "clip_groups_evaluated": len(clip_predictions),
        "sweep": sweep_results,
    }

    json_out = ROOT / "docs" / "application_benchmark_metrics.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = []
    for k in ("2", "3", "4"):
        s = sweep_results[k]
        rows.append(
            f"| `{k}` | {s['step_verification_accuracy_pct']:.2f}% | {s['far_pct']:.2f}% "
            f"({s['false_accepts']}/{s['negative_clips']}) | {s['frr_pct']:.2f}% "
            f"({s['false_rejects']}/{s['positive_clips']}) | {s['bg_false_accepts']}/{s['bg_clips']} | "
            f"{s['wrong_step_false_accepts']}/{s['wrong_step_clips']} | "
            f"{s['mean_delay_frames']} / {s['p95_delay_frames']} | "
            f"{s['mean_delay_sec_at_fps']}s / {s['p95_delay_sec_at_fps']}s |"
        )

    report_md = "\n".join([
        "# Application-Level Temporal Verification Benchmark Report",
        "",
        "> Generated directly by `scripts/evaluation/benchmark_temporal_verification.py` by replaying chronologically ordered unseen clips (`session_004` Val, `session_006` Test, and `72`-image unseen hard-negative holdout) through `YoloStepVerifier` and the exact leaky-bucket confirmation rules from `configs/figures/crane.json`.",
        "",
        "## 1. Benchmark Setup",
        "",
        f"- **Model:** `{fig_cfg['model_path']}`",
        f"- **Device:** `{device}`",
        f"- **Thresholds:** `min_top_gap={min_top_gap}`, `step_min_confidences={step_min_conf}`",
        f"- **Ordered clip groups evaluated:** `{len(clip_predictions)}` (never frame-shuffled)",
        f"- **Delay conversion reference:** `{args.fps_estimate:.1f} FPS`",
        "",
        "## 2. Sensitivity Sweep (`match_streak_required` = 2, 3, 4)",
        "",
        "| Streak | Step Verification Accuracy | FAR (False Accept) | FRR (False Reject) | BG FP Clips | Wrong-Step FP Clips | Delay Frames (Mean / p95) | Est. Delay @ 5 FPS (Mean / p95) |",
        "|:---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## 3. Metric Definitions",
        "",
        "- **Step Verification Accuracy:** `(True Accepts + True Rejects) / Total Clips`",
        "- **FAR (False Acceptance Rate):** `False Accepts / Negative Clips` (includes both pure BG/holdout clips and wrong-step clips)",
        "- **FRR (False Rejection Rate):** `False Rejects / Positive Clips` (valid clips that failed to unlock before clip end)",
        "- **Verification Delay:** Number of ordered frames from clip start until unlock under the leaky-bucket rule",
        "",
        "> **Caveat:** Recorded clip groups are discrete sampled frames from `session_004`, `session_006`, and holdout videos rather than continuous 30 FPS webcam streams; clips shorter than `match_streak_required` frames cannot unlock by definition and contribute to FRR.",
        "",
    ])

    md_out = ROOT / "docs" / "APPLICATION_BENCHMARK_REPORT.md"
    md_out.write_text(report_md, encoding="utf-8")
    print(f"[SAVED] {json_out}")
    print(f"[SAVED] {md_out}")


if __name__ == "__main__":
    main()
