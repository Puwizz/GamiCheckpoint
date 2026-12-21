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
from inference import Detection, DetectorAdapter, StepVerifier
from yolo_verifier import YoloStepVerifier

DEFAULT_FIGURE_CFG = "configs/figures/crane.json"
DEFAULT_DATA = "configs/origami_seg_v4_bg_balanced.yaml"
DEFAULT_HOLDOUT = "data/unseen_hard_negatives_v4_holdout"


class _CachedDetectorAdapter(DetectorAdapter):
    adapter_name = "cached_yolo_detection"
    fusion_mode = "yolo-native"

    def __init__(self, detections: List[Detection]):
        self._detections = detections

    def detect(self, frame_bgr: np.ndarray, imgsz: int = 640) -> List[Detection]:
        return list(self._detections)


def extract_clip_and_frame_key(filename: str) -> Tuple[str, int]:
    """Group frames into chronological recording clips without cross-clip mixing."""
    stem = Path(filename).stem
    vid_match = re.search(r"(VID_\d{8}_\d{6})", stem)
    frame_match = re.search(r"_f(\d+)", stem)
    seq_match = re.search(r"__(\d+)__", stem)
    ts_ms_match = re.search(r"(\d{8})_(\d{6})_(\d{3})$", stem)

    if vid_match:
        clip_id = vid_match.group(1)
        if frame_match:
            return clip_id, int(frame_match.group(1))
        if seq_match:
            return clip_id, int(seq_match.group(1))
        if ts_ms_match:
            return clip_id, int(f"{ts_ms_match.group(2)}{ts_ms_match.group(3)}")
        trailing_match = re.search(r"_(\d+)$", stem)
        return clip_id, int(trailing_match.group(1)) if trailing_match else 0

    hn_match = re.search(r"(HnVideoEditor_\d{4}_\d{2}_\d{2}_\d+)", stem)
    if hn_match:
        clip_id = hn_match.group(1)
        if seq_match:
            return clip_id, int(seq_match.group(1))
        if ts_ms_match:
            return clip_id, int(f"{ts_ms_match.group(2)}{ts_ms_match.group(3)}")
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
    min_frames_for_eligibility: Optional[int] = None,
) -> dict:
    """Aggregate clip-level Accuracy, FAR, FRR, eligible-clip FRR/FAR, and Verification Delay."""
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

    elig_pos = [
        r for r in positive_results
        if min_frames_for_eligibility is None or r.get("frames", 0) >= min_frames_for_eligibility
    ]
    elig_neg = [
        r for r in negative_results
        if min_frames_for_eligibility is None or r.get("frames", 0) >= min_frames_for_eligibility
    ]
    elig_frr = (
        sum(1 for r in elig_pos if not r["unlocked"]) / len(elig_pos) * 100.0
        if elig_pos
        else None
    )
    elig_far = (
        sum(1 for r in elig_neg if r["unlocked"]) / len(elig_neg) * 100.0
        if elig_neg
        else None
    )

    delays = [r["delay_frames"] for r in positive_results if r["unlocked"] and r["delay_frames"] is not None]
    mean_delay_frames = float(np.mean(delays)) if delays else None
    p95_delay_frames = float(np.percentile(delays, 95)) if delays else None
    mean_delay_sec = (mean_delay_frames / fps_estimate) if (mean_delay_frames is not None and fps_estimate > 0) else None
    p95_delay_sec = (p95_delay_frames / fps_estimate) if (p95_delay_frames is not None and fps_estimate > 0) else None

    return {
        "positive_clips": pos_total,
        "eligible_positive_clips": len(elig_pos),
        "negative_clips": neg_total,
        "eligible_negative_clips": len(elig_neg),
        "true_accepts": true_accepts,
        "false_rejects": false_rejects,
        "false_accepts": false_accepts,
        "true_rejects": true_rejects,
        "step_verification_accuracy_pct": round(accuracy, 2),
        "far_pct": round(far, 2),
        "eligible_far_pct": round(elig_far, 2) if elig_far is not None else None,
        "frr_pct": round(frr, 2),
        "eligible_frr_pct": round(elig_frr, 2) if elig_frr is not None else None,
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

    print(f"[INFO] Caching raw YOLO detections for {len(all_groups)} ordered clip groups on device={device}...")
    clip_cached_frames: Dict[Tuple[str, str, Optional[int]], List[Tuple[np.ndarray, List[Detection]]]] = {}

    for key, frame_pairs in sorted(all_groups.items()):
        cached: List[Tuple[np.ndarray, List[Detection]]] = []
        for _frame_idx, img_path in frame_pairs:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            detections = verifier.detector.detect(frame, imgsz=verifier.imgsz)
            cached.append((frame, detections))
        if cached:
            clip_cached_frames[key] = cached

    def _eval_clip_for_target_step(
        cached_frames: List[Tuple[np.ndarray, List[Detection]]],
        target_step: int,
    ) -> List[dict]:
        preds: List[dict] = []
        for frame, detections in cached_frames:
            temp_verifier = StepVerifier(
                detector=_CachedDetectorAdapter(detections),
                classes=tuple(CLASS_NAMES),
                conf_threshold=conf_threshold,
                min_top_gap=min_top_gap,
                step_min_confidences=step_min_conf,
                imgsz=int(fig_cfg.get("imgsz", 640)),
                device="cpu",
            )
            preds.append(temp_verifier.verify_bgr(frame, expected_step=target_step).to_dict())
        return preds

    print("[INFO] Replaying each clip with target-conditioned StepVerifier (zero GT leakage)...")
    sweep_results = {}
    for streak_req in (2, 3, 4):
        pos_results: List[dict] = []
        neg_bg_results: List[dict] = []
        neg_wrong_step_results: List[dict] = []

        for (split_name, clip_id, gt_step), cached_frames in clip_cached_frames.items():
            n_frames = len(cached_frames)
            if gt_step is not None:
                pos_preds = _eval_clip_for_target_step(cached_frames, gt_step)
                target_conf = step_min_conf.get(f"Chk{gt_step}", 55.0)
                pos_out = replay_clip_temporal(
                    pos_preds,
                    target_step=gt_step,
                    match_streak_required=streak_req,
                    min_confidence=target_conf,
                    min_top_gap=min_top_gap,
                )
                pos_out.update({"split": split_name, "clip_id": clip_id, "step": gt_step, "frames": n_frames})
                pos_results.append(pos_out)

                wrong_step = (gt_step % len(CLASS_NAMES)) + 1
                wrong_preds = _eval_clip_for_target_step(cached_frames, wrong_step)
                wrong_conf = step_min_conf.get(f"Chk{wrong_step}", 55.0)
                wrong_out = replay_clip_temporal(
                    wrong_preds,
                    target_step=wrong_step,
                    match_streak_required=streak_req,
                    min_confidence=wrong_conf,
                    min_top_gap=min_top_gap,
                )
                wrong_out.update({"split": split_name, "clip_id": clip_id, "gt_step": gt_step, "target_step": wrong_step, "frames": n_frames})
                neg_wrong_step_results.append(wrong_out)
            else:
                bg_unlocked = False
                for test_step in range(1, len(CLASS_NAMES) + 1):
                    bg_preds = _eval_clip_for_target_step(cached_frames, test_step)
                    bg_check = replay_clip_temporal(
                        bg_preds,
                        target_step=test_step,
                        match_streak_required=streak_req,
                        min_confidence=step_min_conf.get(f"Chk{test_step}", 55.0),
                        min_top_gap=min_top_gap,
                    )
                    if bg_check["unlocked"]:
                        bg_unlocked = True
                        break
                neg_bg_results.append({
                    "unlocked": bg_unlocked,
                    "unlock_frame_idx": None,
                    "delay_frames": None,
                    "split": split_name,
                    "clip_id": clip_id,
                    "frames": n_frames,
                })

        all_neg = neg_bg_results + neg_wrong_step_results
        summary = summarize_temporal_metrics(
            pos_results,
            all_neg,
            fps_estimate=args.fps_estimate,
            min_frames_for_eligibility=streak_req,
        )
        elig_bg = [r for r in neg_bg_results if r["frames"] >= streak_req]
        summary["bg_false_accepts"] = sum(1 for r in neg_bg_results if r["unlocked"])
        summary["bg_clips"] = len(neg_bg_results)
        summary["eligible_bg_clips"] = len(elig_bg)
        summary["wrong_step_false_accepts"] = sum(1 for r in neg_wrong_step_results if r["unlocked"])
        summary["wrong_step_clips"] = len(neg_wrong_step_results)
        sweep_results[str(streak_req)] = summary

    payload = {
        "model": fig_cfg["model_path"],
        "device": device,
        "min_top_gap": min_top_gap,
        "step_min_confidences": step_min_conf,
        "fps_estimate": args.fps_estimate,
        "clip_groups_evaluated": len(clip_cached_frames),
        "sweep": sweep_results,
    }

    json_out = ROOT / "docs" / "application_benchmark_metrics.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = []
    for k in ("2", "3", "4"):
        s = sweep_results[k]
        elig_frr_str = f"{s['eligible_frr_pct']:.2f}%" if s["eligible_frr_pct"] is not None else "N/A"
        elig_far_str = f"{s['eligible_far_pct']:.2f}%" if s["eligible_far_pct"] is not None else "N/A"
        rows.append(
            f"| `{k}` | {s['step_verification_accuracy_pct']:.2f}% | {s['far_pct']:.2f}% "
            f"({s['false_accepts']}/{s['negative_clips']}) | {elig_far_str} ({s['eligible_negative_clips']} clips) | "
            f"{s['frr_pct']:.2f}% ({s['false_rejects']}/{s['positive_clips']}) | "
            f"{elig_frr_str} ({s['eligible_positive_clips']} clips) | "
            f"{s['bg_false_accepts']}/{s['bg_clips']} (elig: {s['eligible_bg_clips']}) | "
            f"{s['wrong_step_false_accepts']}/{s['wrong_step_clips']} | "
            f"{s['mean_delay_frames']} / {s['p95_delay_frames']} | "
            f"{s['mean_delay_sec_at_fps']}s / {s['p95_delay_sec_at_fps']}s |"
        )

    report_md = "\n".join([
        "# Application-Level Temporal Verification Benchmark Report",
        "",
        "> Generated directly by `scripts/evaluation/benchmark_temporal_verification.py` by caching raw YOLO detections once per frame and replaying each chronologically ordered unseen clip (`session_004` Val, `session_006` Test, and `72`-image unseen hard-negative holdout) through `StepVerifier` conditioned strictly on the **target step under test** (zero GT leakage; BG clips tested against all 6 steps).",
        "",
        "## 1. Benchmark Setup",
        "",
        f"- **Model:** `{fig_cfg['model_path']}`",
        f"- **Device:** `{device}`",
        f"- **Thresholds:** `min_top_gap={min_top_gap}`, `step_min_confidences={step_min_conf}`",
        f"- **Ordered clip groups evaluated:** `{len(clip_cached_frames)}` (never frame-shuffled)",
        f"- **Delay conversion reference:** `{args.fps_estimate:.1f} FPS`",
        "",
        "## 2. Sensitivity Sweep (`match_streak_required` = 2, 3, 4)",
        "",
        "| Streak | Accuracy (All) | FAR (All) | FAR (Eligible `len>=k`) | FRR (All) | FRR (Eligible `len>=k`) | BG FP Clips | Wrong-Step FP Clips | Delay Frames (Mean / p95) | Est. Delay @ 5 FPS (Mean / p95) |",
        "|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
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
