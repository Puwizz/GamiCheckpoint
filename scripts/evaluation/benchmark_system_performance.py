"""
System-level end-to-end performance benchmark across FastAPI, decode, YOLO inference, and polygon refinement.
"""

import argparse
import ctypes
import io
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import app.app as app_module
from scripts.path_utils import resolve_project_path, to_portable_path


def summarize_latencies(samples_ms: List[float]) -> dict:
    """Compute count, mean, p50, p95, p99, min, and max latencies in milliseconds."""
    if not samples_ms:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    arr = np.asarray(samples_ms, dtype=float)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MB using stdlib/OS APIs."""
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    if sys.platform == "win32":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = wintypes.HANDLE

        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = get_current_process()
        if get_process_memory_info(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0

    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(rss / divisor, 2)


def _load_sample_jpegs(samples_dir: Path, limit: int) -> List[bytes]:
    origami_paths = sorted(
        p for p in samples_dir.glob("*.*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("bg_")
    )
    fallback_paths = sorted(
        p for p in samples_dir.glob("*.*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    selected_paths = origami_paths if origami_paths else fallback_paths
    blobs: List[bytes] = []
    for img_path in selected_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            blobs.append(buf.tobytes())
        if len(blobs) >= limit:
            break
    return blobs


def parse_args():
    parser = argparse.ArgumentParser(description="System-level performance benchmark for GamiSenpai.")
    parser.add_argument("--samples-dir", type=str, default="data/origami_seg_v4_bg_balanced/images/test")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--requests", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    samples_dir = resolve_project_path(args.samples_dir, root=ROOT)
    blobs = _load_sample_jpegs(samples_dir, limit=max(10, args.requests))
    if not blobs:
        print(f"[ERROR] No sample images found in: {samples_dir}")
        sys.exit(1)

    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else platform.processor() or "CPU"
    rss_before_mb = get_process_rss_mb()

    decode_samples_ms: List[float] = []
    detect_samples_ms: List[float] = []
    api_samples_ms: List[float] = []
    server_header_ms: List[float] = []
    errors = 0

    with TestClient(app_module.app) as client:
        verifier = app_module.state.get_verifier("crane")
        if verifier is None:
            print("[ERROR] Verifier for 'crane' failed to load.")
            sys.exit(1)

        if cuda_available:
            torch.cuda.reset_peak_memory_stats()

        for i in range(args.warmup):
            blob = blobs[i % len(blobs)]
            client.post("/api/predict?figure=crane&expected_step=1", files={"file": ("frame.jpg", blob, "image/jpeg")})

        for i in range(args.requests):
            blob = blobs[i % len(blobs)]

            d0 = time.perf_counter()
            with Image.open(io.BytesIO(blob)) as img:
                decoded = img.convert("RGB")
            decode_samples_ms.append((time.perf_counter() - d0) * 1000.0)

            frame_bgr = cv2.cvtColor(np.array(decoded), cv2.COLOR_RGB2BGR)
            y0 = time.perf_counter()
            verifier.detector.detect(frame_bgr, imgsz=verifier.imgsz)
            detect_samples_ms.append((time.perf_counter() - y0) * 1000.0)

        api_start = time.perf_counter()
        for i in range(args.requests):
            blob = blobs[i % len(blobs)]
            t0 = time.perf_counter()
            res = client.post(
                "/api/predict?figure=crane&expected_step=1",
                files={"file": ("frame.jpg", blob, "image/jpeg")},
            )
            api_samples_ms.append((time.perf_counter() - t0) * 1000.0)
            hdr = res.headers.get("X-Process-Time-Ms")
            if hdr is not None:
                server_header_ms.append(float(hdr))
            if res.status_code != 200:
                errors += 1
        api_total_sec = time.perf_counter() - api_start

    rss_after_mb = get_process_rss_mb()
    gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if cuda_available else None
    effective_fps = round(args.requests / api_total_sec, 2) if api_total_sec > 0 else 0.0
    error_rate_pct = round((errors / args.requests) * 100.0, 2) if args.requests > 0 else 0.0

    decode_stats = summarize_latencies(decode_samples_ms)
    detect_stats = summarize_latencies(detect_samples_ms)
    api_stats = summarize_latencies(api_samples_ms)
    header_stats = summarize_latencies(server_header_ms)

    payload = {
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": cuda_available,
            "device": device_name,
        },
        "config": {
            "warmup_requests": args.warmup,
            "measured_requests": args.requests,
            "samples_dir": to_portable_path(samples_dir, root=ROOT),
            "avg_jpeg_bytes": round(float(np.mean([len(b) for b in blobs])), 1),
            "sample_selection": "origami_frames_only",
        },
        "stages": {
            "jpeg_decode_ms": decode_stats,
            "yolo_detect_and_refine_ms": detect_stats,
            "api_process_header_ms": header_stats,
            "api_roundtrip_testclient_ms": api_stats,
        },
        "throughput_and_resources": {
            "effective_fps": effective_fps,
            "error_rate_pct": error_rate_pct,
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "gpu_peak_allocated_mb": gpu_peak_mb,
        },
    }

    json_out = ROOT / "docs" / "system_performance_metrics.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    vram_str = f"{gpu_peak_mb} MB" if gpu_peak_mb is not None else "N/A (CPU)"
    report_md = "\n".join([
        "# System-Level Performance Benchmark Report",
        "",
        "> Generated directly by `scripts/evaluation/benchmark_system_performance.py` against the live FastAPI app and Run 12 `YoloStepVerifier` using 640px origami-only JPEG uploads (quality=70, excluding `bg_*` frames, matching active browser verification traffic).",
        "",
        "## 1. Test Environment",
        "",
        f"- **OS:** `{payload['environment']['os']}`",
        f"- **Python:** `{payload['environment']['python']}` | **PyTorch:** `{payload['environment']['torch']}`",
        f"- **Device:** `{device_name}` (`CUDA={cuda_available}`)",
        f"- **Warm-up / Measured Requests:** `{args.warmup}` / `{args.requests}` (avg JPEG `{payload['config']['avg_jpeg_bytes']} bytes`)",
        "",
        "## 2. Stage-by-Stage Latency Breakdown",
        "",
        "| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Min (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| JPEG Decode (`PIL.Image.open` + `convert('RGB')`) | {decode_stats['mean_ms']} | {decode_stats['p50_ms']} | {decode_stats['p95_ms']} | {decode_stats['p99_ms']} | {decode_stats['min_ms']} | {decode_stats['max_ms']} |",
        f"| YOLO Detect + `_refine_polygon` | {detect_stats['mean_ms']} | {detect_stats['p50_ms']} | {detect_stats['p95_ms']} | {detect_stats['p99_ms']} | {detect_stats['min_ms']} | {detect_stats['max_ms']} |",
        f"| FastAPI `X-Process-Time-Ms` (Server) | {header_stats['mean_ms']} | {header_stats['p50_ms']} | {header_stats['p95_ms']} | {header_stats['p99_ms']} | {header_stats['min_ms']} | {header_stats['max_ms']} |",
        f"| End-to-End API Roundtrip (`TestClient`) | {api_stats['mean_ms']} | {api_stats['p50_ms']} | {api_stats['p95_ms']} | {api_stats['p99_ms']} | {api_stats['min_ms']} | {api_stats['max_ms']} |",
        "",
        "## 3. Throughput & Resource Usage",
        "",
        f"- **Effective FPS (Sequential API Polling):** `{effective_fps} FPS`",
        f"- **Error Rate:** `{error_rate_pct}%` (`{errors}/{args.requests}`)",
        f"- **Process RSS (before → after):** `{rss_before_mb} MB` → `{rss_after_mb} MB`",
        f"- **Peak GPU VRAM Allocated:** `{vram_str}`",
        "",
        "## 4. Browser Capture-to-Paint Measurement Checklist (Desktop / Mobile)",
        "",
        "Because `TestClient` bypasses real network RTT and webcam encoding, measure browser overhead with DevTools Performance / Network tabs when testing live devices:",
        "1. Capture & JPEG encode time (`cameraAdapter.captureFrameBlob(640, 0.7)`).",
        "2. Network RTT + FastAPI `X-Process-Time-Ms` response header.",
        "3. `hudOverlay.updateFromAPI(...)` Canvas polygon draw time.",
        "4. Compare desktop Wi-Fi vs smartphone HTTPS tunnel (`cloudflared`).",
        "",
    ])

    md_out = ROOT / "docs" / "SYSTEM_PERFORMANCE_BENCHMARK.md"
    md_out.write_text(report_md, encoding="utf-8")
    print(f"[SAVED] {json_out}")
    print(f"[SAVED] {md_out}")


if __name__ == "__main__":
    main()
