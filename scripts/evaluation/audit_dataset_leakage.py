"""
audit_dataset_leakage.py — Standalone Zero-Leakage & Integrity Auditor
========================================================================
Run rigorous multi-stage audit on any dataset split folder:
1. 1:1 Image and Label alignment
2. Strict Session isolation across splits (including bg_session_* files)
3. 0-Byte Background Label verification
4. Cryptographic MD5 Hash exclusivity across splits (and within-split duplicate warnings)
5. Canonical Base-ID exclusivity across splits (catches pre-augmented .rf.<hash> leakage)
Optional: Verify an external benchmark background folder has 0 MD5 overlap with train.

Usage:
    python scripts/evaluation/audit_dataset_leakage.py --dir data/origami_seg_v2_bg_balanced
    python scripts/evaluation/audit_dataset_leakage.py --dir data/origami_seg_v3_bg_balanced
    python scripts/evaluation/audit_dataset_leakage.py --dir data/origami_seg_v3_bg_balanced --benchmark-bg-dir data/background_candidates/02_captures_hard_negatives
"""

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="Audit dataset for Data Leakage and Label Integrity.")
    parser.add_argument(
        "--dir",
        type=str,
        default=str(ROOT / "data" / "origami_seg_v2_bg_balanced"),
        help="Path to dataset directory containing images/ and labels/.",
    )
    parser.add_argument(
        "--benchmark-bg-dir",
        type=str,
        default="",
        help="Optional external background benchmark directory to verify 0 MD5 overlap with train.",
    )
    return parser.parse_args()


def canonical_base_id(filename: str) -> str:
    """Strip Roboflow augmentation suffix (.rf.<hash>) and extension to get canonical frame ID."""
    cleaned = re.sub(r"\.rf\.[0-9a-fA-F]+", "", filename)
    return Path(cleaned).stem


def compute_md5(filepath: Path) -> str:
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def audit_dataset(dataset_dir: Path, benchmark_bg_dir: Optional[Path] = None) -> bool:
    print("=" * 70)
    print("ZERO-LEAKAGE AUDITOR")
    print(f"Auditing Dataset Target: {dataset_dir}")
    print("=" * 70)

    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        return False

    splits = ["train", "val", "test"]
    for s in splits:
        if not (dataset_dir / "images" / s).exists():
            print(f"[ERROR] Missing images/{s} split!")
            return False
        if not (dataset_dir / "labels" / s).exists():
            print(f"[ERROR] Missing labels/{s} split!")
            return False

    # Stage 1: 1:1 Image and Label Alignment
    print("\n[1/5] Checking 1:1 Image and Label Alignment...")
    for s in splits:
        imgs = set(p.stem for p in (dataset_dir / "images" / s).glob("*.*") if p.suffix.lower() in [".jpg", ".png", ".jpeg"])
        lbls = set(p.stem for p in (dataset_dir / "labels" / s).glob("*.txt"))
        missing_lbls = imgs - lbls
        orphan_lbls = lbls - imgs
        if missing_lbls:
            print(f"  [FAIL] {len(missing_lbls)} images in '{s}' are missing label files!")
            return False
        if orphan_lbls:
            print(f"  [FAIL] {len(orphan_lbls)} label files in '{s}' have no matching image!")
            return False
        print(f"  -> {s.upper():<5}: {len(imgs)} images, {len(lbls)} labels [1:1 MATCH]")

    # Stage 2: Session Isolation (match session_NNN anywhere in filename, including bg_session_*)
    print("\n[2/5] Checking Session Isolation Across Splits...")
    session_locations: Dict[str, Set[str]] = defaultdict(set)
    for s in splits:
        for p in (dataset_dir / "images" / s).glob("*.*"):
            m = re.search(r"(session_\d+)", p.name)
            if m:
                session_locations[m.group(1)].add(s)

    leaks = {sess: sp for sess, sp in session_locations.items() if len(sp) > 1}
    if leaks:
        print(f"  [FAIL] Session Leakage Detected! Sessions appearing in multiple splits: {leaks}")
        return False
    
    for sess, sp in sorted(session_locations.items()):
        print(f"  -> {sess} strictly isolated to -> {list(sp)[0].upper()}")
    print("  => Result: PASSED (Zero Session Cross-Contamination)")

    # Stage 3: 0-Byte Background Verification
    print("\n[3/5] Verifying 0-Byte Background Labels...")
    bg_counts = {}
    for s in splits:
        bgs = 0
        for lbl in (dataset_dir / "labels" / s).glob("*.txt"):
            if "bg_" in lbl.name or lbl.stat().st_size == 0:
                if lbl.stat().st_size != 0:
                    print(f"  [FAIL] Background label is NOT 0 bytes: {lbl.name} (size: {lbl.stat().st_size} bytes)")
                    return False
                bgs += 1
        bg_counts[s] = bgs
        print(f"  -> {s.upper():<5}: {bgs} authentic background labels verified at exactly 0 bytes")
    total_bgs = sum(bg_counts.values())
    print(f"  => Result: PASSED ({total_bgs} total clean 0-byte negative samples)")

    # Stage 4: Cryptographic MD5 Hash Exclusivity
    print("\n[4/5] Checking Cross-Split MD5 Hash Exclusivity...")
    split_hashes: Dict[str, Dict[str, Path]] = {s: {} for s in splits}
    within_split_dups: Dict[str, List[List[str]]] = {s: [] for s in splits}
    for s in splits:
        hash_groups: Dict[str, List[str]] = defaultdict(list)
        for p in sorted((dataset_dir / "images" / s).glob("*.*")):
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]:
                h = compute_md5(p)
                hash_groups[h].append(p.name)
                if h not in split_hashes[s]:
                    split_hashes[s][h] = p
        within_split_dups[s] = [names for names in hash_groups.values() if len(names) > 1]
        if within_split_dups[s]:
            print(f"  [WARN] {len(within_split_dups[s])} within-split duplicate MD5 group(s) in '{s}':")
            for pair in within_split_dups[s][:3]:
                print(f"         Duplicate in {s}: {pair}")

    train_hashes = set(split_hashes["train"].keys())
    val_hashes = set(split_hashes["val"].keys())
    test_hashes = set(split_hashes["test"].keys())

    train_val_collision = train_hashes & val_hashes
    train_test_collision = train_hashes & test_hashes
    val_test_collision = val_hashes & test_hashes

    if train_val_collision:
        print(f"  [FAIL] {len(train_val_collision)} identical images found between Train and Val!")
        for h in list(train_val_collision)[:3]:
            print(f"         Collision: {split_hashes['train'][h].name} == {split_hashes['val'][h].name}")
        return False

    if train_test_collision:
        print(f"  [FAIL] {len(train_test_collision)} identical images found between Train and Test!")
        for h in list(train_test_collision)[:3]:
            print(f"         Collision: {split_hashes['train'][h].name} == {split_hashes['test'][h].name}")
        return False

    if val_test_collision:
        print(f"  [FAIL] {len(val_test_collision)} identical images found between Val and Test!")
        for h in list(val_test_collision)[:3]:
            print(f"         Collision: {split_hashes['val'][h].name} == {split_hashes['test'][h].name}")
        return False

    total_unique = len(train_hashes) + len(val_hashes) + len(test_hashes)
    print(f"  -> 0 Hash Collisions across all splits!")
    print(f"  -> Total Unique Images: {total_unique}")
    print("  => Result: PASSED (100% Cryptographically Leak-Free)")

    # Stage 5: Canonical Base-ID / Pre-Augmentation Exclusivity
    print("\n[5/5] Checking Canonical Base-ID (Pre-Augmentation) Exclusivity...")
    split_bases: Dict[str, Dict[str, List[str]]] = {s: defaultdict(list) for s in splits}
    for s in splits:
        for p in (dataset_dir / "images" / s).glob("*.*"):
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]:
                split_bases[s][canonical_base_id(p.name)].append(p.name)

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = set(split_bases[a].keys()) & set(split_bases[b].keys())
        if overlap:
            print(f"  [FAIL] {len(overlap)} canonical base IDs overlap between {a.upper()} and {b.upper()}!")
            for bid in sorted(overlap)[:3]:
                print(f"         Overlap '{bid}': {a}={split_bases[a][bid][:2]} | {b}={split_bases[b][bid][:2]}")
            return False

    print("  -> 0 Canonical Base-ID overlaps across Train / Val / Test")
    print("  => Result: PASSED (Zero Pre-Augmentation Cross-Split Leakage)")

    # Optional Stage: External Benchmark Background Leakage Check
    if benchmark_bg_dir is not None:
        print(f"\n[EXTRA] Checking Benchmark Background Dir for Train Overlap: {benchmark_bg_dir}")
        if not benchmark_bg_dir.exists():
            print(f"  [ERROR] Benchmark background directory not found: {benchmark_bg_dir}")
            return False
        bench_overlaps = []
        bench_total = 0
        for p in sorted(benchmark_bg_dir.rglob("*.*")):
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]:
                bench_total += 1
                h = compute_md5(p)
                if h in train_hashes:
                    bench_overlaps.append((p.name, split_hashes["train"][h].name))
        if bench_overlaps:
            print(f"  [FAIL] Benchmark Leakage Detected! {len(bench_overlaps)}/{bench_total} benchmark images are in TRAIN!")
            for b_name, t_name in bench_overlaps[:3]:
                print(f"         Overlap: benchmark={b_name} == train={t_name}")
            return False
        print(f"  -> Checked {bench_total} benchmark images: 0 overlap with TRAIN [OK]")

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY: DATASET IS 100% CLEAN OF DATA LEAKAGE!")
    print("=" * 70)
    return True


def resolve_project_path(raw: str) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    root_candidate = ROOT / candidate
    if root_candidate.exists():
        return root_candidate
    return candidate


def main():
    args = parse_args()
    target = resolve_project_path(args.dir)
    raw_bench = getattr(args, "benchmark_bg_dir", None)
    if isinstance(raw_bench, str) and raw_bench.strip():
        passed = audit_dataset(target, benchmark_bg_dir=resolve_project_path(raw_bench.strip()))
    else:
        passed = audit_dataset(target)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
