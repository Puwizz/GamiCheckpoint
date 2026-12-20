"""
prepare_v4_bg_dataset.py — Build Zero-Leakage Dataset v4 (v2 Clean + Blank-Paper & Empty-Hand Hard Negatives)
=============================================================================================================
Creates:
1. data/origami_seg_v4_bg_balanced/
   - Base: data/origami_seg_v2_bg_balanced (clean un-augmented origami + 352 existing BG)
   - Added Train Hard Negatives (103 frames, strictly scene-isolated by video):
       * Scene A (Blank paper on yellow-black chair): VID_20261205_154228, 154249, 154753 (67 frames)
       * Scene C (Empty hands on black desk)        : VID_20261205_154843 (36 frames)
   - Val : session_004 clean + 25 BG (356 images, unchanged for fair comparison with Run 9/10/11)
   - Test: session_006 clean + 21 BG (279 images, unchanged for fair comparison with Run 9/10/11)
2. data/unseen_hard_negatives_v4_holdout/ (72 frames, strictly excluded from train/val/test):
   - Scene B (Blank paper on tile floor): VID_20261205_155342, 155709, 155851 (43 frames)
   - Scene D (Desk / laptop / stickers) : VID_20261205_155127, 155150 (29 frames)
3. configs/origami_seg_v4_bg_balanced.yaml

Usage:
    python scripts/dataset/prepare_v4_bg_dataset.py
"""

import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Set

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluation.audit_dataset_leakage import audit_dataset


def to_portable_path(path: Path, root: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()

V2_BG_DATASET = ROOT / "data" / "origami_seg_v2_bg_balanced"
NEW_HN_FRAMES = ROOT / "data" / "unseen_hard_negatives" / "frames"
TARGET_DATASET = ROOT / "data" / "origami_seg_v4_bg_balanced"
HOLDOUT_DIR = ROOT / "data" / "unseen_hard_negatives_v4_holdout"
TARGET_YAML = ROOT / "configs" / "origami_seg_v4_bg_balanced.yaml"

# Scene-isolated video split (0 shared physical scenes between train and holdout)
TRAIN_HN_VIDEOS: Set[str] = {
    "VID_20261205_154228",  # Blank paper on yellow-black chair
    "VID_20261205_154249",  # Blank paper on yellow-black chair
    "VID_20261205_154753",  # Blank paper + hands/passport on yellow-black chair
    "VID_20261205_154843",  # Empty hands on black desk
}

HOLDOUT_HN_VIDEOS: Set[str] = {
    "VID_20261205_155342",  # Blank paper on tile floor (unseen scene)
    "VID_20261205_155709",  # Blank paper on tile floor, portrait (unseen scene)
    "VID_20261205_155851",  # Blank paper on tile floor, portrait (unseen scene)
    "VID_20261205_155127",  # Desk / laptop / stickers, landscape (unseen scene)
    "VID_20261205_155150",  # Desk / laptop / stickers, portrait (unseen scene)
}


def extract_video_id(filename: str) -> str:
    match = re.search(r"(VID_\d+_\d+)", filename)
    return match.group(1) if match else ""


def safe_rmtree(path: Path, retries: int = 5, delay: float = 0.5) -> None:
    """Remove directory tree with brief retries for Windows/OneDrive file locks."""
    for attempt in range(retries):
        try:
            shutil.rmtree(path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def clean_leaf_files(directory: Path) -> None:
    """Remove existing files inside a leaf directory without deleting the directory itself (OneDrive-safe)."""
    directory.mkdir(parents=True, exist_ok=True)
    for item in directory.iterdir():
        if item.is_file():
            item.unlink()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if not dst.exists():
        raise IOError(f"Failed to copy {src} -> {dst}")


def main() -> None:
    assert TRAIN_HN_VIDEOS.isdisjoint(HOLDOUT_HN_VIDEOS), "Train and Holdout video sets must be disjoint!"

    print("=" * 72)
    print("BUILDING ZERO-LEAKAGE DATASET V4 (V2 CLEAN + NEW HARD NEGATIVES)")
    print(f"V2 Base Source : {V2_BG_DATASET}")
    print(f"New HN Frames  : {NEW_HN_FRAMES}")
    print(f"Target Dataset : {TARGET_DATASET}")
    print(f"Holdout Bench  : {HOLDOUT_DIR}")
    print("=" * 72)

    if not V2_BG_DATASET.exists():
        raise FileNotFoundError(f"Missing base v2 dataset: {V2_BG_DATASET}")
    if not NEW_HN_FRAMES.exists():
        raise FileNotFoundError(f"Missing extracted hard-negative frames: {NEW_HN_FRAMES}")

    # 1. Clean leaf files inside target directories (avoids OneDrive rmtree race on Windows)
    for split in ("train", "val", "test"):
        clean_leaf_files(TARGET_DATASET / "images" / split)
        clean_leaf_files(TARGET_DATASET / "labels" / split)
    clean_leaf_files(HOLDOUT_DIR)

    # 2. Copy all splits from v2 clean dataset
    print("\n[STEP 1/3] Copying v2 Clean Base Dataset (train / val / test)...")
    split_counts: Dict[str, int] = {}
    bg_counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        src_img_dir = V2_BG_DATASET / "images" / split
        src_lbl_dir = V2_BG_DATASET / "labels" / split
        dst_img_dir = TARGET_DATASET / "images" / split
        dst_lbl_dir = TARGET_DATASET / "labels" / split

        copied = 0
        bgs = 0
        for img_path in sorted(src_img_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
                continue
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                raise FileNotFoundError(f"Missing label for {img_path}")
            copy_file(img_path, dst_img_dir / img_path.name)
            copy_file(lbl_path, dst_lbl_dir / lbl_path.name)
            copied += 1
            if lbl_path.stat().st_size == 0:
                bgs += 1

        split_counts[split] = copied
        bg_counts[split] = bgs
        print(f"  -> {split.upper():<5}: {copied} images ({bgs} backgrounds)")

    # 3. Route new hard-negative frames strictly by video/scene
    print("\n[STEP 2/3] Distributing New Hard-Negative Frames (Scene-Isolated)...")
    new_train_hn = 0
    new_holdout_hn = 0
    skipped = 0

    for img_path in sorted(NEW_HN_FRAMES.glob("*.*")):
        if img_path.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
            continue
        vid = extract_video_id(img_path.name)
        if vid in TRAIN_HN_VIDEOS:
            stem = f"bg_hn_v4_{img_path.stem}"
            dst_img = TARGET_DATASET / "images" / "train" / f"{stem}{img_path.suffix.lower()}"
            dst_lbl = TARGET_DATASET / "labels" / "train" / f"{stem}.txt"
            copy_file(img_path, dst_img)
            dst_lbl.write_text("", encoding="utf-8")  # 0-byte background label
            new_train_hn += 1
        elif vid in HOLDOUT_HN_VIDEOS:
            copy_file(img_path, HOLDOUT_DIR / img_path.name)
            new_holdout_hn += 1
        else:
            print(f"  [WARN] Unassigned video '{vid}' for {img_path.name}, skipping.")
            skipped += 1

    split_counts["train"] += new_train_hn
    bg_counts["train"] += new_train_hn
    train_bg_pct = (bg_counts["train"] / split_counts["train"]) * 100
    print(f"  -> Added to TRAIN (0-byte BG) : {new_train_hn} frames (scenes: chair blank paper + empty hands)")
    print(f"  -> Saved to HOLDOUT BENCHMARK : {new_holdout_hn} frames (scenes: tile floor blank paper + laptop desk)")
    if skipped:
        print(f"  -> Skipped unassigned frames  : {skipped}")
    print(f"  => Final TRAIN: {split_counts['train']} images ({bg_counts['train']} BG = {train_bg_pct:.2f}%)")

    # 4. Generate YAML Config
    print("\n[STEP 3/3] Generating Dataset YAML Config...")
    holdout_rel = to_portable_path(HOLDOUT_DIR)
    dataset_rel = to_portable_path(TARGET_DATASET)
    yaml_content = "\n".join([
        "# Origami Instance Segmentation Dataset v4 (v2 Clean + Blank-Paper & Empty-Hand Hard Negatives)",
        "# Balanced Zero-Leakage Session Split (Online Augmentation Only — No Roboflow Pre-Aug)",
        f"# Train: session_001, 002, 003, 005 (1,374 clean origami) + {bg_counts['train']} BG ({split_counts['train']} imgs, {train_bg_pct:.1f}% BG)",
        f"# Val:   session_004 clean daylight bedroom + {bg_counts['val']} BG ({split_counts['val']} imgs)",
        f"# Test:  session_006 clean glossy floor tiles + {bg_counts['test']} BG ({split_counts['test']} imgs)",
        f"# Unseen Holdout Hard-Negative Benchmark: {holdout_rel} ({new_holdout_hn} imgs)",
        "",
        f"path: {dataset_rel}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "nc: 6",
        "names: ['Chk1', 'Chk2', 'Chk3', 'Chk4', 'Chk5', 'Chk6']",
        "",
    ])
    TARGET_YAML.write_text(yaml_content, encoding="utf-8")
    print(f"  -> Saved config: {TARGET_YAML}")

    # 5. Run full 5-stage + holdout benchmark leakage audit
    passed = audit_dataset(TARGET_DATASET, benchmark_bg_dir=HOLDOUT_DIR)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
