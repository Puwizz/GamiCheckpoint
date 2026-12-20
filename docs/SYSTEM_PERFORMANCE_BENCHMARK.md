# System-Level Performance Benchmark Report

> Generated directly by `scripts/evaluation/benchmark_system_performance.py` against the live FastAPI app and Run 12 `YoloStepVerifier` using 640px origami-only JPEG uploads (quality=70, excluding `bg_*` frames, matching active browser verification traffic).

## 1. Test Environment

- **OS:** `Windows 10`
- **Python:** `3.11.0` | **PyTorch:** `2.12.0+cpu`
- **Device:** `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` (`CUDA=False`)
- **Warm-up / Measured Requests:** `5` / `30` (avg JPEG `7547.2 bytes`)

## 2. Stage-by-Stage Latency Breakdown

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| JPEG Decode (`PIL.Image.open` + `convert('RGB')`) | 1.02 | 0.84 | 1.5 | 3.31 | 0.6 | 4.01 |
| YOLO Detect + `_refine_polygon` | 216.39 | 177.41 | 474.61 | 637.87 | 168.73 | 704.13 |
| FastAPI `X-Process-Time-Ms` (Server) | 189.94 | 180.36 | 232.74 | 282.9 | 164.73 | 298.24 |
| End-to-End API Roundtrip (`TestClient`) | 191.14 | 181.57 | 234.08 | 284.13 | 166.42 | 299.34 |

## 3. Throughput & Resource Usage

- **Effective FPS (Sequential API Polling):** `5.23 FPS`
- **Error Rate:** `0.0%` (`0/30`)
- **Process RSS (before → after):** `223.78 MB` → `538.56 MB`
- **Peak GPU VRAM Allocated:** `N/A (CPU)`

## 4. Browser Capture-to-Paint Measurement Checklist (Desktop / Mobile)

Because `TestClient` bypasses real network RTT and webcam encoding, measure browser overhead with DevTools Performance / Network tabs when testing live devices:
1. Capture & JPEG encode time (`cameraAdapter.captureFrameBlob(640, 0.7)`).
2. Network RTT + FastAPI `X-Process-Time-Ms` response header.
3. `hudOverlay.updateFromAPI(...)` Canvas polygon draw time.
4. Compare desktop Wi-Fi vs smartphone HTTPS tunnel (`cloudflared`).
