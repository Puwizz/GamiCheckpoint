# System-Level Performance Benchmark Report

> Generated directly by `scripts/evaluation/benchmark_system_performance.py` against the live FastAPI app and Run 12 `YoloStepVerifier` using 640px JPEG uploads (quality=70, matching the browser client).

## 1. Test Environment

- **OS:** `Windows 10`
- **Python:** `3.11.0` | **PyTorch:** `2.12.0+cpu`
- **Device:** `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` (`CUDA=False`)
- **Warm-up / Measured Requests:** `5` / `30` (avg JPEG `11053.3 bytes`)

## 2. Stage-by-Stage Latency Breakdown

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| JPEG Decode (`PIL.Image.open` + `convert('RGB')`) | 1.87 | 2.04 | 2.84 | 2.95 | 0.55 | 2.97 |
| YOLO Detect + `_refine_polygon` | 147.68 | 144.64 | 166.73 | 196.61 | 130.8 | 207.85 |
| FastAPI `X-Process-Time-Ms` (Server) | 157.34 | 156.5 | 242.22 | 244.44 | 8.22 | 245.34 |
| End-to-End API Roundtrip (`TestClient`) | 158.54 | 157.74 | 243.51 | 245.57 | 9.57 | 246.4 |

## 3. Throughput & Resource Usage

- **Effective FPS (Sequential API Polling):** `6.31 FPS`
- **Error Rate:** `0.0%` (`0/30`)
- **Process RSS (before → after):** `223.79 MB` → `534.77 MB`
- **Peak GPU VRAM Allocated:** `N/A (CPU)`

## 4. Browser Capture-to-Paint Measurement Checklist (Desktop / Mobile)

Because `TestClient` bypasses real network RTT and webcam encoding, measure browser overhead with DevTools Performance / Network tabs when testing live devices:
1. Capture & JPEG encode time (`cameraAdapter.captureFrameBlob(640, 0.7)`).
2. Network RTT + FastAPI `X-Process-Time-Ms` response header.
3. `hudOverlay.updateFromAPI(...)` Canvas polygon draw time.
4. Compare desktop Wi-Fi vs smartphone HTTPS tunnel (`cloudflared`).
