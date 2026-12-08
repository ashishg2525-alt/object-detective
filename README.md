# Real-Time Object Detection & Telemetry Web App

A full-stack computer vision web application built with **PyTorch (YOLOv8)**, **OpenCV**, and **FastAPI** that performs real-time object detection across both uploaded images and live webcam streams. Designed with an interactive telemetry dashboard, dynamic confidence thresholding, and persistent **SQLite** detection logging.

![Dashboard Demo](assets/demo.png)

## Key Features
- **Dual Inference Modes:** Supports both static image uploads (`POST /detect`) and live browser webcam frame streaming.
- **Interactive Thresholding:** Real-time confidence slider (`0.10` – `0.95`) to dynamically filter false positives.
- **Telemetry & Audit Logging:** Tracks per-frame inference latency (`ms`) and throughput (`FPS`), storing every detection event in SQLite (`GET /logs`).
- **Automated Benchmarking:** Includes `benchmark.py` to measure multi-frame latency and FPS across local CPU/GPU hardware.

## Tech Stack
- **AI / Computer Vision:** Python, PyTorch, Ultralytics YOLOv8, OpenCV, NumPy
- **Backend & Database:** FastAPI, Uvicorn, SQLite3
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API, MediaDevices WebRTC)

## Performance Benchmarks
Evaluated over 50 consecutive frames (`640x480` resolution, confidence threshold `0.45`):

| Model Weights | Runtime | Avg Latency | Throughput |
| :--- | :--- | :--- | :--- |
| `yolov8n.pt` | PyTorch (Local) | **[XX.XX] ms/frame** | **[XX.X] FPS** |

## Quick Start

1. **Clone the repository**
   ```bash
   git clone [https://github.com/ashishg2525-alt/object-detective.git](https://github.com/ashishg2525-alt/object-detective.git)
   cd object-detective