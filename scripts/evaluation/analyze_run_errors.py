"""
Model-level deep error analysis and failure-case visual gallery generator for YOLO11s-seg runs.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.path_utils import load_dataset_root_from_yaml, resolve_project_path, to_portable_path

DEFAULT_MODEL = "checkpoints/yolo_runs/origami_yolo_run12_yolo11s-seg_v4_bg/weights/best.pt"
DEFAULT_DATA = "configs/origami_seg_v4_bg_balanced.yaml"
DEFAULT_HOLDOUT = "data/unseen_hard_negatives_v4_holdout"
DEFAULT_METRICS_JSON = "docs/origami_yolo_run12_yolo11s-seg_v4_bg_metrics.json"
CLASS_NAMES = ["Chk1", "Chk2", "Chk3", "Chk4", "Chk5", "Chk6"]


def compute_box_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


def parse_yolo_seg_label(label_path: Path, img_w: int, img_h: int) -> List[Tuple[int, List[float]]]:
    """Parse a YOLO segmentation label file into (class_id, [x1, y1, x2, y2]) pixel boxes."""
    if not label_path.exists() or label_path.stat().st_size == 0:
        return []
    items: List[Tuple[int, List[float]]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        xs = coords[0::2]
        ys = coords[1::2]
        if not xs or not ys:
            continue
        x1 = max(0.0, min(1.0, min(xs))) * img_w
        y1 = max(0.0, min(1.0, min(ys))) * img_h
        x2 = max(0.0, min(1.0, max(xs))) * img_w
        y2 = max(0.0, min(1.0, max(ys))) * img_h
        items.append((cls_id, [x1, y1, x2, y2]))
    return items


def match_predictions_to_gt(
    gt_items: List[Tuple[int, List[float]]],
    pred_items: List[Tuple[int, float, List[float]]],
    iou_threshold: float = 0.50,
) -> dict:
    """Greedily match predictions (cls, conf, box) to GT (cls, box) sorted by confidence."""
    sorted_preds = sorted(pred_items, key=lambda p: p[1], reverse=True)
    matched_gt = set()
    tps: List[Tuple[int, float, List[float]]] = []
    fps: List[Tuple[int, float, List[float], Optional[int], float]] = []
    confusion_pairs: List[Tuple[int, int]] = []

    for pred_cls, pred_conf, pred_box in sorted_preds:
        best_same_idx = -1
        best_same_iou = 0.0
        best_any_idx = -1
        best_any_iou = 0.0
        for g_idx, (gt_cls, gt_box) in enumerate(gt_items):
            if g_idx in matched_gt:
                continue
            iou = compute_box_iou(pred_box, gt_box)
            if iou > best_any_iou:
                best_any_iou = iou
                best_any_idx = g_idx
            if gt_cls == pred_cls and iou > best_same_iou:
                best_same_iou = iou
                best_same_idx = g_idx

        if best_same_idx >= 0 and best_same_iou >= iou_threshold:
            matched_gt.add(best_same_idx)
            tps.append((pred_cls, pred_conf, pred_box))
            confusion_pairs.append((pred_cls, pred_cls))
        elif best_any_idx >= 0 and best_any_iou >= iou_threshold:
            gt_cls = gt_items[best_any_idx][0]
            matched_gt.add(best_any_idx)
            fps.append((pred_cls, pred_conf, pred_box, gt_cls, best_any_iou))
            confusion_pairs.append((gt_cls, pred_cls))
        else:
            fps.append((pred_cls, pred_conf, pred_box, None, best_any_iou))

    fns: List[Tuple[int, List[float]]] = [
        gt_items[i] for i in range(len(gt_items)) if i not in matched_gt
    ]
    return {
        "tps": tps,
        "fps": fps,
        "fns": fns,
        "confusion_pairs": confusion_pairs,
    }


def categorize_failure(
    gt_items: List[Tuple[int, List[float]]],
    pred_items: List[Tuple[int, float, List[float]]],
    match_result: dict,
    is_bg: bool,
) -> Optional[str]:
    """Classify the primary failure mode for an image, or None if prediction is clean."""
    fps = match_result["fps"]
    fns = match_result["fns"]
    if not fps and not fns:
        return None
    if is_bg and fps:
        return "FP_BACKGROUND"
    if any(fp[3] is not None for fp in fps):
        return "FP_WRONG_CLASS"
    if fns:
        return "FN_MISSED"
    if fps and pred_items and gt_items:
        return "FP_DUPLICATE_OR_LOCALIZATION"
    return "FP_BACKGROUND"


def draw_failure_overlay(
    image_bgr: np.ndarray,
    gt_items: List[Tuple[int, List[float]]],
    pred_items: List[Tuple[int, float, List[float]]],
    title: str,
    subtitle: str,
) -> np.ndarray:
    """Render annotated GT (green) and prediction (red) boxes with a diagnostic banner."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    for gt_cls, gt_box in gt_items:
        x1, y1, x2, y2 = [int(round(v)) for v in gt_box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (76, 175, 80), 3)
        name = CLASS_NAMES[gt_cls] if 0 <= gt_cls < len(CLASS_NAMES) else str(gt_cls)
        cv2.putText(canvas, f"GT: {name}", (x1, max(26, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (76, 175, 80), 2)

    for pred_cls, pred_conf, pred_box in pred_items:
        x1, y1, x2, y2 = [int(round(v)) for v in pred_box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 76, 231), 2)
        name = CLASS_NAMES[pred_cls] if 0 <= pred_cls < len(CLASS_NAMES) else str(pred_cls)
        cv2.putText(
            canvas,
            f"Pred: {name} {pred_conf * 100:.1f}%",
            (x1, min(h - 12, y2 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (60, 76, 231),
            2,
        )

    banner_h = 58
    cv2.rectangle(canvas, (0, 0), (w, banner_h), (24, 24, 24), -1)
    cv2.putText(canvas, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, subtitle, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1)
    return canvas


def save_confusion_matrix_plot(
    matrices: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save side-by-side normalized Val and Test confusion matrices."""
    labels = CLASS_NAMES + ["BG"]
    fig, axes = plt.subplots(1, len(matrices), figsize=(7.2 * len(matrices), 6.0))
    if len(matrices) == 1:
        axes = [axes]

    for ax, (split_title, raw_mat) in zip(axes, matrices.items()):
        row_sums = raw_mat.sum(axis=1, keepdims=True)
        norm = np.divide(raw_mat, row_sums, out=np.zeros_like(raw_mat, dtype=float), where=row_sums > 0)
        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(split_title)
        for r in range(len(labels)):
            for c in range(len(labels)):
                val = norm[r, c]
                cnt = int(raw_mat[r, c])
                if cnt > 0 or r == c:
                    color = "white" if val > 0.55 else "#1e293b"
                    ax.text(c, r, f"{val:.2f}\n({cnt})", ha="center", va="center", fontsize=7.5, color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Run 12 (v4) Normalized Confusion Matrix (conf=0.25, IoU=0.50)", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_confidence_and_recall_plot(
    tp_confs: List[float],
    fp_confs: List[float],
    val_class_stats: Dict[str, dict],
    test_class_stats: Dict[str, dict],
    output_path: Path,
) -> None:
    """Save TP vs FP confidence histogram alongside per-class Val/Test recall bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    bins = np.linspace(0.25, 1.0, 16)
    ax1.hist(tp_confs, bins=bins, alpha=0.78, color="#2f855a", label=f"TP (n={len(tp_confs)})")
    if fp_confs:
        ax1.hist(fp_confs, bins=bins, alpha=0.82, color="#c53030", label=f"FP (n={len(fp_confs)})")
    ax1.axvline(0.55, color="#1e293b", linestyle="--", linewidth=1.4, label="Chk2-6 threshold (0.55)")
    ax1.axvline(0.35, color="#d97706", linestyle=":", linewidth=1.4, label="Chk1 threshold (0.35)")
    ax1.set_title("Run 12 Prediction Confidence Distribution (Val + Test + Holdout)")
    ax1.set_xlabel("Confidence")
    ax1.set_ylabel("Count")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    val_recalls = [val_class_stats[c]["recall"] * 100.0 for c in CLASS_NAMES]
    test_recalls = [test_class_stats[c]["recall"] * 100.0 for c in CLASS_NAMES]
    ax2.bar(x - width / 2, val_recalls, width, label="Val (session_004)", color="#3182ce")
    ax2.bar(x + width / 2, test_recalls, width, label="Test (session_006)", color="#dd6b20")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Recall (%) @ conf=0.25")
    ax2.set_title("Per-Class Recall on Unseen Sessions")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)
    for idx, (vr, tr) in enumerate(zip(val_recalls, test_recalls)):
        ax2.text(idx - width / 2, vr + 1.5, f"{vr:.0f}", ha="center", fontsize=7.5)
        ax2.text(idx + width / 2, tr + 1.5, f"{tr:.0f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_error_split(
    model: YOLO,
    split_name: str,
    images_dir: Path,
    labels_dir: Optional[Path],
    conf_thresh: float,
    imgsz: int,
    device: str,
) -> dict:
    """Run Run 12 predictions on a split and collect exact TP/FP/FN, confusion matrix, and failures."""
    bg_idx = len(CLASS_NAMES)
    conf_matrix = np.zeros((bg_idx + 1, bg_idx + 1), dtype=int)
    per_cls = {c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0} for c in CLASS_NAMES}
    tp_confs: List[float] = []
    fp_confs: List[float] = []
    failure_records: List[dict] = []
    failure_counts: Counter = Counter()

    image_paths = sorted(
        p for p in images_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = (labels_dir / f"{img_path.stem}.txt") if labels_dir is not None else None
        gt_items = parse_yolo_seg_label(label_path, w, h) if label_path is not None else []
        is_bg = len(gt_items) == 0

        res = model.predict(
            source=img,
            conf=conf_thresh,
            imgsz=imgsz,
            device=device,
            retina_masks=True,
            verbose=False,
        )[0]

        pred_items: List[Tuple[int, float, List[float]]] = []
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            for b in boxes:
                cls_id = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                xyxy = [float(v) for v in b.xyxy[0].tolist()]
                pred_items.append((cls_id, conf, xyxy))

        match = match_predictions_to_gt(gt_items, pred_items, iou_threshold=0.50)

        for gt_cls, _ in gt_items:
            if 0 <= gt_cls < bg_idx:
                per_cls[CLASS_NAMES[gt_cls]]["gt"] += 1

        for pred_cls, pred_conf, _ in match["tps"]:
            tp_confs.append(pred_conf)
            if 0 <= pred_cls < bg_idx:
                per_cls[CLASS_NAMES[pred_cls]]["tp"] += 1
                conf_matrix[pred_cls, pred_cls] += 1

        for pred_cls, pred_conf, _, matched_gt_cls, _ in match["fps"]:
            fp_confs.append(pred_conf)
            if 0 <= pred_cls < bg_idx:
                per_cls[CLASS_NAMES[pred_cls]]["fp"] += 1
            if matched_gt_cls is not None and 0 <= matched_gt_cls < bg_idx and 0 <= pred_cls < bg_idx:
                conf_matrix[matched_gt_cls, pred_cls] += 1
            elif 0 <= pred_cls < bg_idx:
                conf_matrix[bg_idx, pred_cls] += 1

        for gt_cls, _ in match["fns"]:
            if 0 <= gt_cls < bg_idx:
                per_cls[CLASS_NAMES[gt_cls]]["fn"] += 1
                conf_matrix[gt_cls, bg_idx] += 1

        category = categorize_failure(gt_items, pred_items, match, is_bg=is_bg)
        if category is not None:
            failure_counts[category] += 1
            failure_records.append({
                "split": split_name,
                "image": img_path.name,
                "image_path": str(img_path),
                "category": category,
                "gt_classes": [CLASS_NAMES[g[0]] for g in gt_items if 0 <= g[0] < bg_idx],
                "pred_classes": [
                    f"{CLASS_NAMES[p[0]]}({p[1] * 100:.1f}%)"
                    for p in pred_items
                    if 0 <= p[0] < bg_idx
                ],
                "gt_items": gt_items,
                "pred_items": pred_items,
                "max_pred_conf": max((p[1] for p in pred_items), default=0.0),
            })

    class_stats = {}
    for cls_name, s in per_cls.items():
        tp, fp = s["tp"], s["fp"]
        fn = max(0, s["gt"] - tp)
        s["fn"] = fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if s["gt"] == 0 else 0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        class_stats[cls_name] = {
            **s,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    return {
        "split": split_name,
        "total_images": len(image_paths),
        "conf_threshold": conf_thresh,
        "confusion_matrix": conf_matrix,
        "class_stats": class_stats,
        "tp_confs": tp_confs,
        "fp_confs": fp_confs,
        "failure_counts": dict(failure_counts),
        "failures": failure_records,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Deep error analysis for Run 12 YOLO11s-seg.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=str, default=DEFAULT_DATA)
    parser.add_argument("--holdout-dir", type=str, default=DEFAULT_HOLDOUT)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-gallery", type=int, default=10)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device if args.device else ("0" if torch.cuda.is_available() else "cpu")
    model_path = resolve_project_path(args.model, root=ROOT)
    data_yaml = resolve_project_path(args.data, root=ROOT)
    holdout_dir = resolve_project_path(args.holdout_dir, root=ROOT)
    dataset_root = load_dataset_root_from_yaml(
        data_yaml,
        default_root=ROOT / "data" / "origami_seg_v4_bg_balanced",
        root=ROOT,
    )

    if not model_path.exists():
        print(f"[ERROR] Model weights not found: {model_path}")
        sys.exit(1)

    print(f"[INFO] Running Run 12 error analysis on device={device} conf={args.conf}")
    model = YOLO(str(model_path))

    val_res = evaluate_error_split(
        model,
        "val",
        dataset_root / "images" / "val",
        dataset_root / "labels" / "val",
        args.conf,
        args.imgsz,
        device,
    )
    test_res = evaluate_error_split(
        model,
        "test",
        dataset_root / "images" / "test",
        dataset_root / "labels" / "test",
        args.conf,
        args.imgsz,
        device,
    )
    holdout_res = evaluate_error_split(
        model,
        "holdout",
        holdout_dir,
        None,
        args.conf,
        args.imgsz,
        device,
    )

    assets_dir = ROOT / "docs" / "assets"
    cm_path = assets_dir / "run12_confusion_matrix_normalized.png"
    conf_path = assets_dir / "run12_confidence_distribution.png"
    gallery_dir = assets_dir / "failure_cases"
    if gallery_dir.exists():
        for old_img in gallery_dir.glob("*.jpg"):
            old_img.unlink()
    gallery_dir.mkdir(parents=True, exist_ok=True)

    save_confusion_matrix_plot(
        {
            "Val (session_004)": val_res["confusion_matrix"],
            "Test (session_006)": test_res["confusion_matrix"],
        },
        cm_path,
    )
    save_confidence_and_recall_plot(
        val_res["tp_confs"] + test_res["tp_confs"],
        val_res["fp_confs"] + test_res["fp_confs"] + holdout_res["fp_confs"],
        val_res["class_stats"],
        test_res["class_stats"],
        conf_path,
    )

    category_order = ["FP_WRONG_CLASS", "FN_MISSED", "FP_DUPLICATE_OR_LOCALIZATION", "FP_BACKGROUND"]
    all_failures = val_res["failures"] + test_res["failures"] + holdout_res["failures"]
    by_category: Dict[str, List[dict]] = defaultdict(list)
    for rec in sorted(
        all_failures,
        key=lambda r: (0 if r["split"] == "val" else 1, -r["max_pred_conf"], r["image"]),
    ):
        by_category[rec["category"]].append(rec)

    selected_failures: List[dict] = []
    seen_buckets: Counter = Counter()
    cursors: Dict[str, int] = {cat: 0 for cat in category_order}
    while len(selected_failures) < args.max_gallery:
        added_any = False
        for cat in category_order:
            items = by_category.get(cat, [])
            while cursors[cat] < len(items):
                candidate = items[cursors[cat]]
                cursors[cat] += 1
                bucket = (candidate["split"], candidate["category"], ",".join(candidate["gt_classes"]))
                if seen_buckets[bucket] >= 2:
                    continue
                selected_failures.append(candidate)
                seen_buckets[bucket] += 1
                added_any = True
                break
            if len(selected_failures) >= args.max_gallery:
                break
        if not added_any:
            break

    gallery_entries = []
    for idx, rec in enumerate(selected_failures, start=1):
        img = cv2.imread(rec["image_path"])
        if img is None:
            continue
        out_name = f"{idx:02d}_{rec['split']}_{rec['category'].lower()}.jpg"
        title = f"{rec['split'].upper()} | {rec['category']}"
        subtitle = f"GT={rec['gt_classes']}  Pred={rec['pred_classes']}  ({rec['image']})"
        annotated = draw_failure_overlay(img, rec["gt_items"], rec["pred_items"], title, subtitle)
        out_file = gallery_dir / out_name
        cv2.imwrite(str(out_file), annotated)
        gallery_entries.append({
            "file": f"assets/failure_cases/{out_name}",
            "split": rec["split"],
            "category": rec["category"],
            "image": rec["image"],
            "gt_classes": rec["gt_classes"],
            "pred_classes": rec["pred_classes"],
        })

    all_tp = val_res["tp_confs"] + test_res["tp_confs"]
    all_fp = val_res["fp_confs"] + test_res["fp_confs"] + holdout_res["fp_confs"]

    def _conf_summary(vals: List[float]) -> dict:
        if not vals:
            return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
        arr = np.asarray(vals, dtype=float)
        return {
            "count": int(len(arr)),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    baseline_metrics = {}
    metrics_json_path = ROOT / DEFAULT_METRICS_JSON
    if metrics_json_path.exists():
        baseline_metrics = json.loads(metrics_json_path.read_text(encoding="utf-8"))

    export_payload = {
        "model": to_portable_path(model_path, root=ROOT),
        "conf_threshold": args.conf,
        "iou_threshold": 0.50,
        "device": device,
        "confidence_summary": {
            "tp": _conf_summary(all_tp),
            "fp": _conf_summary(all_fp),
        },
        "splits": {
            "val": {
                "total_images": val_res["total_images"],
                "failure_counts": val_res["failure_counts"],
                "class_stats": val_res["class_stats"],
                "confusion_matrix": val_res["confusion_matrix"].tolist(),
            },
            "test": {
                "total_images": test_res["total_images"],
                "failure_counts": test_res["failure_counts"],
                "class_stats": test_res["class_stats"],
                "confusion_matrix": test_res["confusion_matrix"].tolist(),
            },
            "holdout": {
                "total_images": holdout_res["total_images"],
                "failure_counts": holdout_res["failure_counts"],
                "fp_count": len(holdout_res["fp_confs"]),
            },
        },
        "failure_gallery": gallery_entries,
    }

    json_out = ROOT / "docs" / "run12_error_analysis.json"
    json_out.write_text(json.dumps(export_payload, indent=2), encoding="utf-8")

    def _build_class_rows(stats: Dict[str, dict], map_dict: dict) -> str:
        rows = []
        for cls_name in CLASS_NAMES:
            s = stats[cls_name]
            m = map_dict.get(cls_name, {})
            map50 = f"{m['map50']:.2f}%" if "map50" in m else "N/A"
            map95 = f"{m['map50_95']:.2f}%" if "map50_95" in m else "N/A"
            rows.append(
                f"| `{cls_name}` | {s['gt']} | {s['tp']} | {s['fp']} | {s['fn']} | "
                f"{s['precision'] * 100:.2f}% | {s['recall'] * 100:.2f}% | {map50} | {map95} |"
            )
        return "\n".join(rows)

    val_map_cls = baseline_metrics.get("val_metrics", {}).get("per_class_seg", {})
    test_map_cls = baseline_metrics.get("test_metrics", {}).get("per_class_seg", {})
    gallery_md = "\n\n".join(
        f"### {i}. `{g['split'].upper()}` — `{g['category']}`\n"
        f"- **Image:** `{g['image']}`\n"
        f"- **GT:** `{g['gt_classes']}` | **Pred:** `{g['pred_classes']}`\n\n"
        f"![{g['category']}]({g['file']})"
        for i, g in enumerate(gallery_entries, start=1)
    ) or "No failure cases detected at `conf=0.25`."

    tp_sum = export_payload["confidence_summary"]["tp"]
    fp_sum = export_payload["confidence_summary"]["fp"]
    val_fail_str = json.dumps(val_res["failure_counts"], ensure_ascii=False)
    test_fail_str = json.dumps(test_res["failure_counts"], ensure_ascii=False)
    holdout_fail_str = json.dumps(holdout_res["failure_counts"], ensure_ascii=False)

    report_md = "\n".join([
        "# Run 12 (`v4`) Model Error Analysis & Failure Case Gallery",
        "",
        f"> Generated directly by `scripts/evaluation/analyze_run_errors.py` against real unseen splits (`session_004` Val, `session_006` Test, and `{holdout_res['total_images']}`-image unseen hard-negative holdout) at `conf={args.conf}`, `IoU=0.50`.",
        "",
        "## 1. Visual Diagnostics (Run 12)",
        "",
        "![Run 12 Normalized Confusion Matrix](assets/run12_confusion_matrix_normalized.png)",
        "",
        "![Run 12 Confidence Distribution and Recall](assets/run12_confidence_distribution.png)",
        "",
        "## 2. Confidence Distribution Summary (Val + Test + Holdout)",
        "",
        "| Bucket | Count | Mean | Median | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **TP** | {tp_sum['count']} | {tp_sum['mean']} | {tp_sum['median']} | {tp_sum['min']} | {tp_sum['max']} |",
        f"| **FP** | {fp_sum['count']} | {fp_sum['mean']} | {fp_sum['median']} | {fp_sum['min']} | {fp_sum['max']} |",
        "",
        "## 3. Per-Class Error Breakdown",
        "",
        f"> Per-class `FN = GT - TP` so `TP + FN == GT` holds strictly (wrong-class predictions count as both an `FP` for the predicted class and an `FN` for the true class).",
        "",
        f"### Validation Set (`session_004`, {val_res['total_images']} images — daylight bedroom + 25 BG)",
        "",
        "| Class | GT | TP | FP | FN | Precision | Recall | Mask mAP50 | Mask mAP50-95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _build_class_rows(val_res["class_stats"], val_map_cls),
        "",
        f"- **Failure counts:** `{val_fail_str}`",
        "",
        f"### Test Set (`session_006`, {test_res['total_images']} images — glossy floor tiles + 21 BG)",
        "",
        "| Class | GT | TP | FP | FN | Precision | Recall | Mask mAP50 | Mask mAP50-95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _build_class_rows(test_res["class_stats"], test_map_cls),
        "",
        f"- **Failure counts:** `{test_fail_str}`",
        "",
        f"### Unseen Holdout Hard Negatives ({holdout_res['total_images']} images)",
        "",
        f"- **False Positives @ `conf={args.conf}`:** `{len(holdout_res['fp_confs'])} / {holdout_res['total_images']}`",
        f"- **Failure counts:** `{holdout_fail_str}`",
        "",
        "## 4. Failure Case Gallery",
        "",
        gallery_md,
        "",
    ])

    md_out = ROOT / "docs" / "FAILURE_ANALYSIS.md"
    md_out.write_text(report_md, encoding="utf-8")
    print(f"[SAVED] {cm_path}")
    print(f"[SAVED] {conf_path}")
    print(f"[SAVED] {json_out}")
    print(f"[SAVED] {md_out}")


if __name__ == "__main__":
    main()
